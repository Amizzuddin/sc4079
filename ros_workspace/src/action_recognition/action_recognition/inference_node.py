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

Supports two input modes (controlled by the ``--input_mode`` argument):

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

Usage
-----
  # Point cloud input (default):
  ros2 run action_recognition inference_node -- \\
      --checkpoint ./checkpoints/best.pth \\
      --pointcloud_topic /camera/depth/color/points

  # Depth image input:
  ros2 run action_recognition inference_node -- \\
      --checkpoint ./checkpoints/best.pth \\
      --input_mode depth \\
      --depth_topic /camera/depth/image_rect_raw/viz

  # Show all options:
  ros2 run action_recognition inference_node -- --help
"""
from __future__ import annotations

import argparse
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
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, PointCloud2
    from std_msgs.msg import String
    from visualization_msgs.msg import Marker, MarkerArray

    _ROS_AVAILABLE = True
except ImportError:
    _ROS_AVAILABLE = False

from action_recognition.models import build_model
from action_recognition.utils.depth import CameraIntrinsics, depth_image_to_pointcloud, normalize_pointcloud

log = logging.getLogger("inference_node")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="UST-SSM Action Recognition — Inference Node",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Required
    p.add_argument(
        "--checkpoint",
        required=True,
        help="Path to trained .pth checkpoint file",
    )

    # Input mode
    p.add_argument(
        "--input_mode",
        default="pointcloud",
        choices=["pointcloud", "depth"],
        help="Input source: 'pointcloud' (PointCloud2) or 'depth' (Image 16UC1)",
    )
    p.add_argument(
        "--pointcloud_topic",
        default="/camera/depth/color/points",
        help="PointCloud2 topic (pointcloud mode)",
    )
    p.add_argument(
        "--depth_topic",
        default="/camera/depth/image_rect_raw/viz",
        help="Decompressed depth image topic (depth mode)",
    )

    # Inference control
    p.add_argument(
        "--confidence_threshold",
        type=float,
        default=0.3,
        help="Minimum confidence to publish a prediction",
    )
    p.add_argument(
        "--inference_rate",
        type=float,
        default=2.0,
        help="Maximum inferences per second",
    )
    p.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="Inference device",
    )

    return p.parse_args()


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

    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("action_recognition_inference")

        # ── Store CLI args ───────────────────────────────────────────────────
        self._input_mode = args.input_mode
        self._confidence_threshold = args.confidence_threshold

        # ── Device ───────────────────────────────────────────────────────────
        device_str = args.device
        if device_str == "cuda" and not torch.cuda.is_available():
            self.get_logger().warn("CUDA not available — using CPU")
            device_str = "cpu"
        self._device = torch.device(device_str)

        # ── Load model ───────────────────────────────────────────────────────
        self.get_logger().info(f"Loading checkpoint: {args.checkpoint}")
        self._model, self._cfg, self._class_names = load_checkpoint(args.checkpoint, self._device)
        self._T = self._cfg.get("T", 8)
        self._N = self._cfg.get("N", 512)
        self._intrinsics = CameraIntrinsics.default_realsense_d435()

        self.get_logger().info(
            f"Model loaded: {len(self._class_names)} classes, " f"T={self._T}, N={self._N}, device={self._device}"
        )
        self.get_logger().info(f"Classes: {self._class_names}")

        # ── Sliding window buffer (stores (N, 3) point clouds) ───────────────
        self._frame_buffer: deque[np.ndarray] = deque(maxlen=self._T)
        # Keep latest raw (un-normalised) points for bounding-box visualisation
        self._latest_raw_pts: Optional[np.ndarray] = None

        # ── Publishers ───────────────────────────────────────────────────────
        self._pub_result = self.create_publisher(String, "/action_recognition/result", 10)
        self._pub_scores = self.create_publisher(String, "/action_recognition/scores", 10)
        self._pub_marker = self.create_publisher(MarkerArray, "/action_recognition/marker", 10)

        # ── Subscriber (based on input mode) ─────────────────────────────────
        if self._input_mode == "pointcloud":
            self._sub = self.create_subscription(
                PointCloud2,
                args.pointcloud_topic,
                self._on_pointcloud,
                qos_profile_sensor_data,
            )
            self.get_logger().info(f"Mode: pointcloud — subscribed to {args.pointcloud_topic}")
        else:
            self._sub = self.create_subscription(
                Image,
                args.depth_topic,
                self._on_depth,
                qos_profile_sensor_data,
            )
            self.get_logger().info(f"Mode: depth — subscribed to {args.depth_topic}")

        # ── Rate limiter ─────────────────────────────────────────────────────
        timer_period = 1.0 / max(args.inference_rate, 0.1)
        self._inference_ready = False
        self._timer = self.create_timer(timer_period, self._run_inference)

        self.get_logger().info(
            f"Inference node ready — rate={args.inference_rate:.1f} Hz, " f"threshold={self._confidence_threshold}"
        )

    # ── PointCloud2 callback ─────────────────────────────────────────────────

    def _on_pointcloud(self, msg: "PointCloud2") -> None:
        """Extract XYZ, sub-sample to N points, normalise, and buffer."""
        try:
            xyz = pointcloud2_to_xyz(msg)  # (M, 3) float32
            pts = _sample_or_pad(xyz, self._N)  # (N, 3)
            self._latest_raw_pts = pts.copy()  # store before normalisation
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
            self._latest_raw_pts = pts.copy()  # store before normalisation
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

        # Always publish top-K scores for debugging
        top_k = min(5, len(probs))
        top_indices = probs.argsort()[::-1][:top_k]
        scores = {
            self._class_names[i] if i < len(self._class_names) else f"class_{i}": float(probs[i]) for i in top_indices
        }
        scores_msg = String()
        scores_msg.data = json.dumps(scores, indent=None)
        self._pub_scores.publish(scores_msg)

        # Publish RViz marker (always, so the HUD stays visible)
        self._publish_marker(pred_name, pred_conf, pred_conf >= self._confidence_threshold)

    # ── RViz marker publishing ───────────────────────────────────────────────

    def _publish_marker(
        self,
        action_name: str,
        confidence: float,
        above_threshold: bool,
    ) -> None:
        """
        Publish an AlphaAction-style 3D bounding box with an action label.

        The bounding box wraps around the latest raw point cloud.
        A coloured label bar sits on top of the box showing the predicted
        action class and confidence.  Colour reflects confidence:
          green (>=0.7), yellow (>=0.4), red (<0.4), grey (below threshold).
        """
        raw = self._latest_raw_pts
        if raw is None or raw.shape[0] == 0:
            return

        now = self.get_clock().now().to_msg()
        frame_id = "camera_link"

        # ── Compute axis-aligned bounding box ────────────────────────────────
        pt_min = raw.min(axis=0)  # (3,)
        pt_max = raw.max(axis=0)  # (3,)
        centre = (pt_min + pt_max) / 2.0
        extent = pt_max - pt_min  # width/height/depth of box
        # Add a small margin so the box doesn't clip the outermost points
        margin = 0.02
        extent = extent + margin

        # ── Colour based on confidence ───────────────────────────────────────
        if not above_threshold:
            r, g, b = 0.6, 0.6, 0.6  # grey
            label = f"({confidence:.0%})"
        elif confidence >= 0.7:
            r, g, b = 0.15, 0.85, 0.25  # green
            label = action_name.replace("_", " ").title()
        elif confidence >= 0.4:
            r, g, b = 1.0, 0.85, 0.0  # yellow
            label = action_name.replace("_", " ").title()
        else:
            r, g, b = 1.0, 0.3, 0.2  # red
            label = action_name.replace("_", " ").title()

        display_text = f"{label}  {confidence:.0%}"

        markers: list = []

        # ── 1. Wireframe bounding box (LINE_LIST) ────────────────────────────
        bbox = Marker()
        bbox.header.stamp = now
        bbox.header.frame_id = frame_id
        bbox.ns = "action_recognition"
        bbox.id = 0
        bbox.type = Marker.LINE_LIST
        bbox.action = Marker.ADD
        bbox.pose.orientation.w = 1.0
        bbox.scale.x = 0.005  # line width in metres
        bbox.color.r = r
        bbox.color.g = g
        bbox.color.b = b
        bbox.color.a = 0.9
        bbox.lifetime.sec = 2

        # 12 edges of an axis-aligned box
        x0, y0, z0 = float(pt_min[0] - margin / 2), float(pt_min[1] - margin / 2), float(pt_min[2] - margin / 2)
        x1, y1, z1 = float(pt_max[0] + margin / 2), float(pt_max[1] + margin / 2), float(pt_max[2] + margin / 2)

        from geometry_msgs.msg import Point

        corners = [
            Point(x=x0, y=y0, z=z0),  # 0: min corner
            Point(x=x1, y=y0, z=z0),  # 1
            Point(x=x1, y=y1, z=z0),  # 2
            Point(x=x0, y=y1, z=z0),  # 3
            Point(x=x0, y=y0, z=z1),  # 4: max-Z face
            Point(x=x1, y=y0, z=z1),  # 5
            Point(x=x1, y=y1, z=z1),  # 6
            Point(x=x0, y=y1, z=z1),  # 7
        ]
        # Edge pairs (bottom, top, verticals)
        edges = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),  # bottom face
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),  # top face
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),  # vertical edges
        ]
        for a, b_idx in edges:
            bbox.points.append(corners[a])
            bbox.points.append(corners[b_idx])
        markers.append(bbox)

        # ── 2. Label bar on top of box (CUBE) ────────────────────────────────
        bar_height = 0.04
        bar = Marker()
        bar.header.stamp = now
        bar.header.frame_id = frame_id
        bar.ns = "action_recognition"
        bar.id = 1
        bar.type = Marker.CUBE
        bar.action = Marker.ADD
        bar.pose.position.x = float(centre[0])
        bar.pose.position.y = float(centre[1])
        bar.pose.position.z = float(z1 + bar_height / 2)
        bar.pose.orientation.w = 1.0
        bar.scale.x = float(extent[0])  # match box width
        bar.scale.y = float(extent[1])  # match box depth
        bar.scale.z = bar_height
        bar.color.r = r
        bar.color.g = g
        bar.color.b = b
        bar.color.a = 0.85
        bar.lifetime.sec = 2
        markers.append(bar)

        # ── 3. Action text on top of bar (TEXT_VIEW_FACING) ──────────────────
        txt = Marker()
        txt.header.stamp = now
        txt.header.frame_id = frame_id
        txt.ns = "action_recognition"
        txt.id = 2
        txt.type = Marker.TEXT_VIEW_FACING
        txt.action = Marker.ADD
        txt.pose.position.x = float(centre[0])
        txt.pose.position.y = float(centre[1])
        txt.pose.position.z = float(z1 + bar_height + 0.01)
        txt.pose.orientation.w = 1.0
        txt.scale.z = 0.04  # text height
        txt.color.r = 1.0
        txt.color.g = 1.0
        txt.color.b = 1.0
        txt.color.a = 1.0
        txt.text = display_text
        txt.lifetime.sec = 2
        markers.append(txt)

        ma = MarkerArray()
        ma.markers = markers
        self._pub_marker.publish(ma)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────


def main(ros_args: Optional[List[str]] = None) -> None:
    if not _ROS_AVAILABLE:
        print("ERROR: rclpy not available. Run inside a ROS2 environment.")
        raise SystemExit(1)

    args = parse_args()

    log.info(f"Checkpoint   : {args.checkpoint}")
    log.info(f"Input mode   : {args.input_mode}")
    log.info(f"Device       : {args.device}")
    if args.input_mode == "pointcloud":
        log.info(f"PC topic     : {args.pointcloud_topic}")
    else:
        log.info(f"Depth topic  : {args.depth_topic}")

    rclpy.init(args=ros_args)
    node = ActionRecognitionNode(args)
    with contextlib.suppress(KeyboardInterrupt):
        rclpy.spin(node)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
