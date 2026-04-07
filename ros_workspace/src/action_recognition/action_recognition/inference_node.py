#!/usr/bin/env python3
################################################################################
#  Filename:      action_recognition/inference_node.py                         #
#  Project:       Action Recognition                                           #
#  Created Date:  Monday, April 7th 2026                                       #
#  Description:   ROS2 node that runs real-time action recognition inference   #
#                 on a live depth stream using a trained UST-SSM checkpoint.    #
#  --------------------------------------------------------------------------- #
#  HISTORY:                                                                    #
#  Date         By    Comments                                                 #
#  ----------   ---   -------------------------------------------------------- #
#  2026-04-07         Initial implementation                                   #
################################################################################
"""
inference_node.py
=================
ROS2 node for real-time action recognition using a trained UST-SSM model.

Subscribes to a decompressed depth image topic, buffers T frames in a
sliding window, converts each frame to a point cloud, and runs the model
to predict an action class.

Published topics
----------------
  /action_recognition/result   (std_msgs/String)   — predicted class name
  /action_recognition/scores   (std_msgs/String)   — JSON top-K scores

Parameters (ROS2)
-----------------
  checkpoint_path : str   — path to trained .pth checkpoint (required)
  depth_topic     : str   — depth image topic (default: /camera/depth/image_rect_raw/viz)
  confidence_threshold : float — minimum confidence to publish (default: 0.3)
  inference_rate  : float — max inferences per second (default: 2.0)

Usage
-----
  ros2 run action_recognition inference_node \
      --ros-args \
      -p checkpoint_path:=./checkpoints/best.pth \
      -p depth_topic:=/camera/depth/image_rect_raw/viz

  # Or for offline testing with a bag:
  ros2 bag play /path/to/bag &
  ros2 run action_recognition inference_node \
      --ros-args -p checkpoint_path:=./checkpoints/best.pth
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
    from sensor_msgs.msg import Image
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
# ROS2 Inference Node
# ─────────────────────────────────────────────────────────────────────────────


class ActionRecognitionNode(Node):  # type: ignore[misc]
    """
    Real-time action recognition from a depth image stream.

    Maintains a sliding window of T depth frames, converts them to point
    clouds, and runs the UST-SSM model at a configurable rate.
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
            "depth_topic",
            "/camera/depth/image_rect_raw/viz",
            ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING,
                description="Decompressed depth image topic (16UC1)",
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
        depth_topic = self.get_parameter("depth_topic").value
        self._confidence_threshold = self.get_parameter("confidence_threshold").value
        inference_rate = self.get_parameter("inference_rate").value
        device_str = self.get_parameter("device").value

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

        # ── Sliding window buffer ────────────────────────────────────────────
        self._frame_buffer: deque[np.ndarray] = deque(maxlen=self._T)

        # ── Publishers ───────────────────────────────────────────────────────
        self._pub_result = self.create_publisher(String, "/action_recognition/result", 10)
        self._pub_scores = self.create_publisher(String, "/action_recognition/scores", 10)

        # ── Subscriber ───────────────────────────────────────────────────────
        self._sub_depth = self.create_subscription(
            Image,
            depth_topic,
            self._on_depth,
            qos_profile_sensor_data,
        )
        self.get_logger().info(f"Subscribed to depth topic: {depth_topic}")

        # ── Rate limiter ─────────────────────────────────────────────────────
        timer_period = 1.0 / max(inference_rate, 0.1)
        self._inference_ready = False
        self._timer = self.create_timer(timer_period, self._run_inference)

        self.get_logger().info(
            f"Inference node ready — rate={inference_rate:.1f} Hz, " f"threshold={self._confidence_threshold}"
        )

    # ── Depth callback ───────────────────────────────────────────────────────

    def _on_depth(self, msg: Image) -> None:
        """Buffer incoming depth frames."""
        depth: np.ndarray
        try:
            if msg.encoding == "16UC1":
                depth = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width)
            elif msg.encoding == "32FC1":
                depth = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width)
            else:
                self.get_logger().warn(f"Unsupported depth encoding: {msg.encoding}", throttle_duration_sec=5.0)
                return
        except ValueError as e:
            self.get_logger().warn(f"Depth decode error: {e}", throttle_duration_sec=5.0)
            return

        self._frame_buffer.append(depth)

        # Signal that we have enough frames for inference
        if len(self._frame_buffer) >= self._T:
            self._inference_ready = True

    # ── Inference (timer-driven) ─────────────────────────────────────────────

    @torch.no_grad()
    def _run_inference(self) -> None:
        """Run model inference on the buffered frames."""
        if not self._inference_ready:
            return
        self._inference_ready = False

        # Snapshot the current buffer
        frames = list(self._frame_buffer)
        if len(frames) < self._T:
            return

        # Convert depth frames → point cloud video tensor
        try:
            pcv_list = []
            recent_frames = frames[-self._T :]
            for depth in recent_frames:
                pts = depth_image_to_pointcloud(depth, self._intrinsics, self._N)
                pts = normalize_pointcloud(pts)
                pcv_list.append(pts)

            pcv = np.stack(pcv_list, axis=0)  # (T, N, 3)
            pcv_tensor = torch.from_numpy(pcv).unsqueeze(0).to(self._device, dtype=torch.float32)  # (1, T, N, 3)
        except Exception as e:
            self.get_logger().warn(f"Point cloud conversion error: {e}", throttle_duration_sec=5.0)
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
