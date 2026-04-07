#!/usr/bin/env python3
################################################################################
#  Filename:      action_recognition/inference_node.py                         #
#  Project:       Action Recognition                                           #
#  Created Date:  Monday, April 7th 2026                                       #
#  Description:   ROS2 node that runs real-time action recognition inference   #
#                 on a live point cloud or depth stream using a trained         #
#                 UST-SSM checkpoint.                                           #
#  --------------------------------------------------------------------------- #
#  HISTORY:                                                                    #
#  Date         By    Comments                                                 #
#  ----------   ---   -------------------------------------------------------- #
#  2026-04-07         Initial implementation (depth image input)               #
#  2026-04-07         Add PointCloud2 input support as primary mode             #
################################################################################
"""
inference_node.py
=================
ROS2 node for real-time action recognition using a trained UST-SSM model.

Supports two input modes (controlled by the ``input_mode`` parameter):

  ``pointcloud`` (default)
      Subscribes to sensor_msgs/PointCloud2 and extracts XYZ points directly.

  ``depth``
      Subscribes to sensor_msgs/Image (16UC1 / 32FC1 depth) and converts
      each frame to a point cloud via pinhole back-projection.

In both modes the node buffers T frames in a sliding window, normalises
each point cloud, and runs the UST-SSM model to predict an action class.

Published topics
----------------
  /action_recognition/result   (std_msgs/String)   — predicted class name
  /action_recognition/scores   (std_msgs/String)   — JSON top-K scores

Parameters (ROS2)
-----------------
  checkpoint_path      : str   — path to trained .pth checkpoint (required)
  input_mode           : str   — 'pointcloud' or 'depth' (default: pointcloud)
  pointcloud_topic     : str   — PointCloud2 topic (default: /camera/depth/color/points)
  depth_topic          : str   — depth image topic (default: /camera/depth/image_rect_raw/viz)
  confidence_threshold : float — minimum confidence to publish (default: 0.3)
  inference_rate       : float — max inferences per second (default: 2.0)
  device               : str   — 'cuda' or 'cpu' (default: cuda)

Usage
-----
  # Point cloud input (default):
  ros2 run action_recognition inference_node \\
      --ros-args \\
      -p checkpoint_path:=./checkpoints/best.pth \\
      -p pointcloud_topic:=/camera/depth/color/points

  # Depth image input:
  ros2 run action_recognition inference_node \\
      --ros-args \\
      -p checkpoint_path:=./checkpoints/best.pth \\
      -p input_mode:=depth \\
      -p depth_topic:=/camera/depth/image_rect_raw/viz
"""
from __future__ import annotations

import contextlib
import json
import logging
from collections import deque
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

try:
    import rclpy
    from rcl_interfaces.msg import ParameterDescriptor, ParameterType
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, PointCloud2
    from std_msgs.msg import String

    _ROS_AVAILABLE = True
except ImportError:
    _ROS_AVAILABLE = False

from action_recognition.models import build_model
from action_recognition.utils.depth import CameraIntrinsics, depth_image_to_pointcloud, normalize_pointcloud

log = logging.getLogger("inference_node")


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────


def load_checkpoint(checkpoint_path: str, device: torch.device) -> tuple[torch.nn.Module, dict, list[str]]:
    """
    Load a trained UST-SSM checkpoint.

    Returns (model, config_dict, class_names).
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    cfg = ckpt["config"]

    model = build_model(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    # Try to recover class names from checkpoint dir
    class_names: list[str] = []
    class_names_path = Path(checkpoint_path).parent / "class_names.json"
    if class_names_path.exists():
        with open(class_names_path) as f:
            class_names = json.load(f)

    # Fallback: generate generic names
    if not class_names:
        num_classes = cfg.get("num_classes", 20)
        class_names = [f"class_{i}" for i in range(num_classes)]

    return model, cfg, class_names


# ─────────────────────────────────────────────────────────────────────────────
# PointCloud2 helpers
# ─────────────────────────────────────────────────────────────────────────────


def pointcloud2_to_xyz(msg: "PointCloud2") -> np.ndarray:
    """
    Extract (M, 3) float32 XYZ array from a sensor_msgs/PointCloud2 message.

    Handles both structured (with named fields) and dense formats.
    Filters out NaN / inf points.
    """

    # Build a dtype from the PointCloud2 fields
    _DTYPE_MAP = {
        1: np.int8,
        2: np.uint8,
        3: np.int16,
        4: np.uint16,
        5: np.int32,
        6: np.uint32,
        7: np.float32,
        8: np.float64,
    }

    fields = {f.name: f for f in msg.fields}
    if "x" not in fields or "y" not in fields or "z" not in fields:
        raise ValueError(f"PointCloud2 missing x/y/z fields. Available: {list(fields.keys())}")

    point_step = msg.point_step
    n_points = msg.width * msg.height
    raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(n_points, point_step)

    xyz = np.empty((n_points, 3), dtype=np.float32)
    for i, axis in enumerate(("x", "y", "z")):
        f = fields[axis]
        dt = _DTYPE_MAP.get(f.datatype, np.float32)
        xyz[:, i] = np.frombuffer(
            raw[:, f.offset : f.offset + np.dtype(dt).itemsize].tobytes(),
            dtype=dt,
        ).astype(np.float32)

    # Filter invalid points
    valid = np.isfinite(xyz).all(axis=1)
    return xyz[valid]


def _sample_or_pad(pts: np.ndarray, num_points: int) -> np.ndarray:
    """Sub-sample or pad a point cloud to exactly num_points."""
    n = pts.shape[0]
    if n == 0:
        return np.zeros((num_points, 3), dtype=np.float32)
    rng = np.random.default_rng()
    if n >= num_points:
        idx = rng.choice(n, num_points, replace=False)
    else:
        idx = np.concatenate([np.arange(n), rng.choice(n, num_points - n, replace=True)])
    return pts[idx]


# ─────────────────────────────────────────────────────────────────────────────
# ROS2 Inference Node
# ─────────────────────────────────────────────────────────────────────────────


class ActionRecognitionNode(Node):  # type: ignore[misc]
    """
    Real-time action recognition from a point cloud or depth image stream.

    Maintains a sliding window of T frames, converts each to a normalised
    point cloud (N, 3), and runs the UST-SSM model at a configurable rate.
    """

    def __init__(self) -> None:
        super().__init__("action_recognition_inference")

        # ── Declare parameters ───────────────────────────────────────────────
        self.declare_parameter(
            "checkpoint_path",
            "",
            ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING,
                description="Path to trained .pth checkpoint file",
            ),
        )
        self.declare_parameter(
            "input_mode",
            "pointcloud",
            ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING,
                description="Input mode: 'pointcloud' or 'depth'",
            ),
        )
        self.declare_parameter(
            "pointcloud_topic",
            "/camera/depth/color/points",
            ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING,
                description="PointCloud2 topic (pointcloud mode)",
            ),
        )
        self.declare_parameter(
            "depth_topic",
            "/camera/depth/image_rect_raw/viz",
            ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING,
                description="Decompressed depth image topic (depth mode)",
            ),
        )
        self.declare_parameter(
            "confidence_threshold",
            0.3,
            ParameterDescriptor(
                type=ParameterType.PARAMETER_DOUBLE,
                description="Minimum confidence to publish a prediction",
            ),
        )
        self.declare_parameter(
            "inference_rate",
            2.0,
            ParameterDescriptor(
                type=ParameterType.PARAMETER_DOUBLE,
                description="Maximum inferences per second",
            ),
        )
        self.declare_parameter(
            "device",
            "cuda",
            ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING,
                description="Inference device: 'cuda' or 'cpu'",
            ),
        )

        # ── Read parameters ──────────────────────────────────────────────────
        checkpoint_path = self.get_parameter("checkpoint_path").value
        self._input_mode = self.get_parameter("input_mode").value
        pointcloud_topic = self.get_parameter("pointcloud_topic").value
        depth_topic = self.get_parameter("depth_topic").value
        self._confidence_threshold = self.get_parameter("confidence_threshold").value
        inference_rate = self.get_parameter("inference_rate").value
        device_str = self.get_parameter("device").value

        if self._input_mode not in ("pointcloud", "depth"):
            self.get_logger().fatal(f"Invalid input_mode '{self._input_mode}'. Use 'pointcloud' or 'depth'.")
            raise SystemExit(1)

        if not checkpoint_path:
            self.get_logger().fatal(
                "checkpoint_path parameter is required. "
                "Usage: ros2 run action_recognition inference_node "
                "--ros-args -p checkpoint_path:=./checkpoints/best.pth"
            )
            raise SystemExit(1)

        # ── Device ───────────────────────────────────────────────────────────
        if device_str == "cuda" and not torch.cuda.is_available():
            self.get_logger().warn("CUDA not available — using CPU")
            device_str = "cpu"
        self._device = torch.device(device_str)

        # ── Load model ───────────────────────────────────────────────────────
        self.get_logger().info(f"Loading checkpoint: {checkpoint_path}")
        self._model, self._cfg, self._class_names = load_checkpoint(checkpoint_path, self._device)
        self._T = self._cfg.get("T", 8)
        self._N = self._cfg.get("N", 512)
        self._intrinsics = CameraIntrinsics.default_realsense_d435()

        self.get_logger().info(
            f"Model loaded: {len(self._class_names)} classes, " f"T={self._T}, N={self._N}, device={self._device}"
        )
        self.get_logger().info(f"Classes: {self._class_names}")

        # ── Sliding window buffer (stores (N, 3) point clouds) ───────────────
        self._frame_buffer: deque[np.ndarray] = deque(maxlen=self._T)

        # ── Publishers ───────────────────────────────────────────────────────
        self._pub_result = self.create_publisher(String, "/action_recognition/result", 10)
        self._pub_scores = self.create_publisher(String, "/action_recognition/scores", 10)

        # ── Subscriber (based on input mode) ─────────────────────────────────
        if self._input_mode == "pointcloud":
            self._sub = self.create_subscription(
                PointCloud2,
                pointcloud_topic,
                self._on_pointcloud,
                qos_profile_sensor_data,
            )
            self.get_logger().info(f"Mode: pointcloud — subscribed to {pointcloud_topic}")
        else:
            self._sub = self.create_subscription(
                Image,
                depth_topic,
                self._on_depth,
                qos_profile_sensor_data,
            )
            self.get_logger().info(f"Mode: depth — subscribed to {depth_topic}")

        # ── Rate limiter ─────────────────────────────────────────────────────
        timer_period = 1.0 / max(inference_rate, 0.1)
        self._inference_ready = False
        self._timer = self.create_timer(timer_period, self._run_inference)

        self.get_logger().info(
            f"Inference node ready — rate={inference_rate:.1f} Hz, " f"threshold={self._confidence_threshold}"
        )

    # ── PointCloud2 callback ─────────────────────────────────────────────────

    def _on_pointcloud(self, msg: "PointCloud2") -> None:
        """Extract XYZ, sub-sample to N points, normalise, and buffer."""
        try:
            xyz = pointcloud2_to_xyz(msg)  # (M, 3) float32
            pts = _sample_or_pad(xyz, self._N)  # (N, 3)
            pts = normalize_pointcloud(pts)  # (N, 3)
        except Exception as e:
            self.get_logger().warn(f"PointCloud2 parse error: {e}", throttle_duration_sec=5.0)
            return

        self._frame_buffer.append(pts)
        if len(self._frame_buffer) >= self._T:
            self._inference_ready = True

    # ── Depth callback ───────────────────────────────────────────────────────

    def _on_depth(self, msg: "Image") -> None:
        """Convert depth image to point cloud, normalise, and buffer."""
        depth: np.ndarray
        try:
            if msg.encoding == "16UC1":
                depth = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width)
            elif msg.encoding == "32FC1":
                depth = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width)
            else:
                self.get_logger().warn(
                    f"Unsupported depth encoding: {msg.encoding}",
                    throttle_duration_sec=5.0,
                )
                return
        except ValueError as e:
            self.get_logger().warn(f"Depth decode error: {e}", throttle_duration_sec=5.0)
            return

        try:
            pts = depth_image_to_pointcloud(depth, self._intrinsics, self._N)
            pts = normalize_pointcloud(pts)
        except Exception as e:
            self.get_logger().warn(f"Depth→pointcloud error: {e}", throttle_duration_sec=5.0)
            return

        self._frame_buffer.append(pts)
        if len(self._frame_buffer) >= self._T:
            self._inference_ready = True

    # ── Inference (timer-driven) ─────────────────────────────────────────────

    @torch.no_grad()
    def _run_inference(self) -> None:
        """Run model inference on the buffered point cloud frames."""
        if not self._inference_ready:
            return
        self._inference_ready = False

        # Snapshot the current buffer (each entry is (N, 3) normalised)
        frames = list(self._frame_buffer)
        if len(frames) < self._T:
            return

        # Stack into point cloud video tensor
        try:
            recent_frames = frames[-self._T :]
            pcv = np.stack(recent_frames, axis=0)  # (T, N, 3)
            pcv_tensor = torch.from_numpy(pcv).unsqueeze(0).to(self._device, dtype=torch.float32)  # (1, T, N, 3)
        except Exception as e:
            self.get_logger().warn(f"Point cloud tensor error: {e}", throttle_duration_sec=5.0)
            return

        # Forward pass
        try:
            logits = self._model(pcv_tensor)  # (1, C)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        except Exception as e:
            self.get_logger().error(f"Model inference error: {e}", throttle_duration_sec=5.0)
            return

        # Best prediction
        pred_idx = int(probs.argmax())
        pred_conf = float(probs[pred_idx])
        pred_name = self._class_names[pred_idx] if pred_idx < len(self._class_names) else f"class_{pred_idx}"

        # Publish result (only if above threshold)
        if pred_conf >= self._confidence_threshold:
            result_msg = String()
            result_msg.data = f"{pred_name} ({pred_conf:.2f})"
            self._pub_result.publish(result_msg)

            self.get_logger().info(f"Prediction: {pred_name} (confidence={pred_conf:.3f})")

        # Always publish top-K scores for debugging
        top_k = min(5, len(probs))
        top_indices = probs.argsort()[::-1][:top_k]
        scores = {
            self._class_names[i] if i < len(self._class_names) else f"class_{i}": float(probs[i]) for i in top_indices
        }
        scores_msg = String()
        scores_msg.data = json.dumps(scores, indent=None)
        self._pub_scores.publish(scores_msg)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────


def main(args: Optional[List[str]] = None) -> None:
    if not _ROS_AVAILABLE:
        print("ERROR: rclpy not available. Run inside a ROS2 environment.")
        raise SystemExit(1)

    rclpy.init(args=args)
    node = ActionRecognitionNode()
    with contextlib.suppress(KeyboardInterrupt):
        rclpy.spin(node)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
