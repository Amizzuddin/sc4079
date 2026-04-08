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
#  2026-04-07         Integrate with person_detector_node (per-person infer)   #
################################################################################
"""
inference_node.py
=================
ROS2 node for real-time action recognition using a trained UST-SSM model.

Requires ``person_detector`` to be running. The inference node:
  1. Subscribes to PointCloud2 (or depth Image) for raw point data.
  2. Subscribes to ``/person_detection/persons`` (JSON) from the person
     detector, which provides per-person bounding boxes.
  3. For each detected person, crops the point cloud to the person’s
     bounding box, buffers T frames, and runs UST-SSM.
  4. Publishes per-person action results + 3D bounding box markers.

If no persons are detected, **no inference runs** (saves GPU).

Published topics
----------------
  /action_recognition/result   (std_msgs/String)   — predicted class name
  /action_recognition/scores   (std_msgs/String)   — JSON top-K scores
  /action_recognition/marker   (MarkerArray)        — per-person 3D bbox

Usage
-----
  # First start the person detector:
  ros2 launch action_recognition person_detection.launch.py

  # Then start inference (pointcloud mode):
  ros2 run action_recognition inference_node --ros-args \\
      -p checkpoint_path:=./checkpoints/best.pth \\
      -p pointcloud_topic:=/camera/depth/color/points

  # Depth image mode:
  ros2 run action_recognition inference_node --ros-args \\
      -p checkpoint_path:=./checkpoints/best.pth \\
      -p input_mode:=depth \\
      -p depth_topic:=/camera/depth/image_rect_raw/viz

  # Show all parameters:
  ros2 param list /action_recognition_inference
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
# Model loading
# ─────────────────────────────────────────────────────────────────────────────


def load_checkpoint(
    checkpoint_path: str,
    device: torch.device,
    classes_yaml: str = "",
) -> tuple[torch.nn.Module, dict, list[str]]:
    """
    Load a trained UST-SSM checkpoint.

    Returns (model, config_dict, class_names).

    Class name resolution (first match wins):
      1. ``classes_yaml`` parameter (explicit YAML file)
      2. ``class_names.json`` next to the checkpoint
      3. Generic ``class_0``, ``class_1``, … fallback
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    cfg = ckpt["config"]

    model = build_model(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    num_classes = cfg.get("num_classes", 20)
    class_names: list[str] = []

    # 1. Explicit classes YAML (e.g. ntu_rgbd_60_classes.yaml)
    if classes_yaml:
        yaml_path = Path(classes_yaml)
        if yaml_path.exists():
            import yaml

            with open(yaml_path) as f:
                classes_cfg = yaml.safe_load(f)
            actions = classes_cfg.get("actions", {})
            class_names = [actions[k] for k in sorted(actions.keys())]
            log.info(f"Loaded {len(class_names)} class names from {yaml_path}")

    # 2. class_names.json next to checkpoint
    if not class_names:
        class_names_path = Path(checkpoint_path).parent / "class_names.json"
        if class_names_path.exists():
            with open(class_names_path) as f:
                class_names = json.load(f)
            log.info(f"Loaded {len(class_names)} class names from {class_names_path}")

    # 3. Fallback: generic names
    if not class_names:
        class_names = [f"class_{i}" for i in range(num_classes)]
        log.warning(
            f"No class names found — using generic names (class_0 … class_{num_classes - 1}). "
            "Set 'classes_yaml' parameter to a classes YAML file for readable labels."
        )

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


class _PersonTracker:
    """Per-person sliding window of normalised point cloud frames."""

    def __init__(self, person_id: str, T: int) -> None:
        self.person_id = person_id
        self.frames: deque[np.ndarray] = deque(maxlen=T)
        self.bbox_min: Optional[np.ndarray] = None
        self.bbox_max: Optional[np.ndarray] = None


class ActionRecognitionNode(Node):  # type: ignore[misc]
    """
    Real-time action recognition from a point cloud or depth image stream.

    Integrates with ``person_detector`` node:
      - Subscribes to ``/person_detection/persons`` for per-person bounding boxes.
      - Crops the raw point cloud per-person, buffers T frames, runs UST-SSM.
      - No persons detected → no inference (saves GPU, avoids false positives).
    """

    def __init__(self) -> None:
        super().__init__("action_recognition_inference")

        # ── Declare ROS2 parameters ──────────────────────────────────────────
        self.declare_parameter(
            "checkpoint_path",
            "",
            ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING,
                description="Path to trained .pth checkpoint file (required)",
            ),
        )
        self.declare_parameter(
            "input_mode",
            "pointcloud",
            ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING,
                description="'pointcloud' (PointCloud2) or 'depth' (Image 16UC1)",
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
        self.declare_parameter(
            "classes_yaml",
            "",
            ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING,
                description="Path to classes YAML (e.g. config/ntu_rgbd_60_classes.yaml). "
                "Overrides class names from checkpoint directory.",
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
        classes_yaml = self.get_parameter("classes_yaml").value

        if not checkpoint_path:
            self.get_logger().fatal(
                "Parameter 'checkpoint_path' is required. "
                "Set it via launch file or: -p checkpoint_path:=/path/to/best.pth"
            )
            raise SystemExit(1)

        # ── Device ───────────────────────────────────────────────────────────
        if device_str == "cuda" and not torch.cuda.is_available():
            self.get_logger().warn("CUDA not available — using CPU")
            device_str = "cpu"
        self._device = torch.device(device_str)

        # ── Load model ───────────────────────────────────────────────────────
        self.get_logger().info(f"Loading checkpoint: {checkpoint_path}")
        self._model, self._cfg, self._class_names = load_checkpoint(checkpoint_path, self._device, classes_yaml)
        self._T = self._cfg.get("T", 8)
        self._N = self._cfg.get("N", 512)
        self._intrinsics = CameraIntrinsics.default_realsense_d435()

        self.get_logger().info(
            f"Model loaded: {len(self._class_names)} classes, " f"T={self._T}, N={self._N}, device={self._device}"
        )
        self.get_logger().info(f"Classes: {self._class_names}")

        # ── Per-person trackers ──────────────────────────────────────────────
        self._trackers: dict[str, _PersonTracker] = {}

        # ── Latest raw point cloud (all scene points) ────────────────────────
        self._latest_xyz: Optional[np.ndarray] = None
        self._sensor_frame_id: str = "camera_link"

        # ── Latest person detections from person_detector_node ────────────────
        self._latest_persons: list[dict] = []

        # ── Publishers ───────────────────────────────────────────────────────
        self._pub_result = self.create_publisher(String, "/action_recognition/result", 10)
        self._pub_scores = self.create_publisher(String, "/action_recognition/scores", 10)
        self._pub_marker = self.create_publisher(MarkerArray, "/action_recognition/marker", 10)

        # ── Person detection subscriber ──────────────────────────────────────
        self._sub_persons = self.create_subscription(
            String,
            "/person_detection/persons",
            self._on_persons,
            10,
        )
        self.get_logger().info("Subscribed to /person_detection/persons")

        # ── Point cloud / depth subscriber ───────────────────────────────────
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
        self._timer = self.create_timer(timer_period, self._run_inference)

        self.get_logger().info(
            f"Inference node ready — rate={inference_rate:.1f} Hz, " f"threshold={self._confidence_threshold}"
        )

    # ── Person detection callback ────────────────────────────────────────────

    def _on_persons(self, msg: "String") -> None:
        """Receive person detections from person_detector_node."""
        try:
            data = json.loads(msg.data)
            self._latest_persons = data.get("persons", [])
            frame_id = data.get("frame_id", "camera_link")
            if frame_id:
                self._sensor_frame_id = frame_id
        except (json.JSONDecodeError, KeyError) as e:
            self.get_logger().warn(f"Person detection parse error: {e}", throttle_duration_sec=5.0)

    # ── PointCloud2 callback ─────────────────────────────────────────────────

    def _on_pointcloud(self, msg: "PointCloud2") -> None:
        """Cache latest full-scene XYZ point cloud."""
        try:
            self._latest_xyz = pointcloud2_to_xyz(msg)
            self._sensor_frame_id = msg.header.frame_id or "camera_link"
        except Exception as e:
            self.get_logger().warn(f"PointCloud2 parse error: {e}", throttle_duration_sec=5.0)

    # ── Depth callback ───────────────────────────────────────────────────────

    def _on_depth(self, msg: "Image") -> None:
        """Convert depth image to point cloud (full scene) and cache."""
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
            full_n = max(self._N * 4, 2048)
            self._latest_xyz = depth_image_to_pointcloud(depth, self._intrinsics, full_n)
            self._sensor_frame_id = msg.header.frame_id or "camera_link"
        except Exception as e:
            self.get_logger().warn(f"Depth→pointcloud error: {e}", throttle_duration_sec=5.0)

    # ── Per-person point cloud cropping ──────────────────────────────────────

    def _crop_person_points(self, xyz: np.ndarray, bbox_min: list, bbox_max: list) -> Optional[np.ndarray]:
        """
        Crop scene points to a person's bounding box and sub-sample to N.

        Returns (N, 3) point cloud or None if too few points.
        """
        bmin = np.array(bbox_min, dtype=np.float32)
        bmax = np.array(bbox_max, dtype=np.float32)
        margin = 0.03
        bmin -= margin
        bmax += margin

        mask = np.all((xyz >= bmin) & (xyz <= bmax), axis=1)
        cropped = xyz[mask]

        if cropped.shape[0] < 20:
            return None

        return _sample_or_pad(cropped, self._N)

    # ── Inference (timer-driven, per-person) ─────────────────────────────────

    @torch.no_grad()
    def _run_inference(self) -> None:
        """
        Run model inference for each detected person.

        For each person from person_detector_node:
          1. Crop the raw scene point cloud to person bbox.
          2. Normalise and buffer the cropped points in a per-person tracker.
          3. When the tracker has T frames, run UST-SSM and publish results.
        """
        persons = self._latest_persons
        xyz = self._latest_xyz

        if not persons or xyz is None or xyz.shape[0] < 50:
            self._clear_markers()
            self._trackers.clear()
            return

        all_markers: list = []
        active_ids: set[str] = set()

        for person in persons:
            pid = person["id"]
            active_ids.add(pid)
            bbox_min = person["bbox_min"]
            bbox_max = person["bbox_max"]

            # Get or create tracker
            if pid not in self._trackers:
                self._trackers[pid] = _PersonTracker(pid, self._T)
            tracker = self._trackers[pid]
            tracker.bbox_min = np.array(bbox_min, dtype=np.float32)
            tracker.bbox_max = np.array(bbox_max, dtype=np.float32)

            # Crop and buffer
            cropped = self._crop_person_points(xyz, bbox_min, bbox_max)
            if cropped is None:
                continue

            normalised = normalize_pointcloud(cropped)
            tracker.frames.append(normalised)

            if len(tracker.frames) < self._T:
                continue

            # Stack into tensor and run model
            try:
                frames_list = list(tracker.frames)
                recent = frames_list[-self._T :]
                pcv = np.stack(recent, axis=0)  # (T, N, 3)
                pcv_t = torch.from_numpy(pcv).unsqueeze(0).to(self._device, dtype=torch.float32)  # (1, T, N, 3)

                logits = self._model(pcv_t)  # (1, C)
                probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            except Exception as e:
                self.get_logger().error(f"Inference error ({pid}): {e}", throttle_duration_sec=5.0)
                continue

            # Best prediction
            pred_idx = int(probs.argmax())
            pred_conf = float(probs[pred_idx])
            pred_name = self._class_names[pred_idx] if pred_idx < len(self._class_names) else f"class_{pred_idx}"
            above = pred_conf >= self._confidence_threshold

            # Publish result
            if above:
                result_msg = String()
                result_msg.data = json.dumps(
                    {
                        "person": pid,
                        "action": pred_name,
                        "confidence": round(pred_conf, 3),
                    }
                )
                self._pub_result.publish(result_msg)

            # Publish top-K scores
            top_k = min(5, len(probs))
            top_indices = probs.argsort()[::-1][:top_k]
            scores = {
                self._class_names[i] if i < len(self._class_names) else f"class_{i}": round(float(probs[i]), 4)
                for i in top_indices
            }
            scores_msg = String()
            scores_msg.data = json.dumps({"person": pid, "scores": scores})
            self._pub_scores.publish(scores_msg)

            # Build markers for this person
            person_markers = self._build_person_markers(pid, tracker, pred_name, pred_conf, above)
            all_markers.extend(person_markers)

        # Remove trackers for persons no longer detected
        gone = set(self._trackers.keys()) - active_ids
        for pid in gone:
            del self._trackers[pid]

        if all_markers:
            ma = MarkerArray()
            ma.markers = all_markers
            self._pub_marker.publish(ma)
        else:
            self._clear_markers()

    def _clear_markers(self) -> None:
        """Publish DELETEALL to remove stale markers."""
        ma = MarkerArray()
        m = Marker()
        m.action = Marker.DELETEALL
        m.ns = "action_recognition"
        ma.markers = [m]
        self._pub_marker.publish(ma)

    # ── Per-person marker building ───────────────────────────────────────────

    def _build_person_markers(
        self,
        person_id: str,
        tracker: _PersonTracker,
        action_name: str,
        confidence: float,
        above_threshold: bool,
    ) -> list:
        """
        Build AlphaAction-style 3D bounding box + action label markers
        for a single detected person.
        """
        if tracker.bbox_min is None or tracker.bbox_max is None:
            return []

        now = self.get_clock().now().to_msg()
        frame_id = self._sensor_frame_id

        pt_min = tracker.bbox_min
        pt_max = tracker.bbox_max
        margin = 0.02
        centre = (pt_min + pt_max) / 2.0
        extent = (pt_max - pt_min) + margin

        # Colour based on confidence
        if not above_threshold:
            r, g, b = 0.6, 0.6, 0.6
            label = f"({confidence:.0%})"
        elif confidence >= 0.7:
            r, g, b = 0.15, 0.85, 0.25
            label = action_name.replace("_", " ").title()
        elif confidence >= 0.4:
            r, g, b = 1.0, 0.85, 0.0
            label = action_name.replace("_", " ").title()
        else:
            r, g, b = 1.0, 0.3, 0.2
            label = action_name.replace("_", " ").title()

        display_text = f"{label}  {confidence:.0%}"

        # Person index for marker ID offset
        try:
            pidx = int(person_id.split("_")[-1])
        except (ValueError, IndexError):
            pidx = 0
        id_base = pidx * 10

        x0 = float(pt_min[0] - margin / 2)
        y0 = float(pt_min[1] - margin / 2)
        z0 = float(pt_min[2] - margin / 2)
        x1 = float(pt_max[0] + margin / 2)
        y1 = float(pt_max[1] + margin / 2)
        z1 = float(pt_max[2] + margin / 2)

        from geometry_msgs.msg import Point

        markers: list = []

        # 1. Wireframe bounding box
        bbox = Marker()
        bbox.header.stamp = now
        bbox.header.frame_id = frame_id
        bbox.ns = "action_recognition"
        bbox.id = id_base
        bbox.type = Marker.LINE_LIST
        bbox.action = Marker.ADD
        bbox.pose.orientation.w = 1.0
        bbox.scale.x = 0.005
        bbox.color.r = r
        bbox.color.g = g
        bbox.color.b = b
        bbox.color.a = 0.9
        bbox.lifetime.sec = 2

        corners = [
            Point(x=x0, y=y0, z=z0),
            Point(x=x1, y=y0, z=z0),
            Point(x=x1, y=y1, z=z0),
            Point(x=x0, y=y1, z=z0),
            Point(x=x0, y=y0, z=z1),
            Point(x=x1, y=y0, z=z1),
            Point(x=x1, y=y1, z=z1),
            Point(x=x0, y=y1, z=z1),
        ]
        edges = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ]
        for a_idx, b_idx in edges:
            bbox.points.append(corners[a_idx])
            bbox.points.append(corners[b_idx])
        markers.append(bbox)

        # 2. Label bar on front face
        bar_height = 0.04
        bar_depth = 0.01
        bar = Marker()
        bar.header.stamp = now
        bar.header.frame_id = frame_id
        bar.ns = "action_recognition"
        bar.id = id_base + 1
        bar.type = Marker.CUBE
        bar.action = Marker.ADD
        bar.pose.position.x = float(centre[0])
        bar.pose.position.y = float(y0 - bar_height / 2)
        bar.pose.position.z = float(z0 - bar_depth / 2)
        bar.pose.orientation.w = 1.0
        bar.scale.x = float(extent[0])
        bar.scale.y = bar_height
        bar.scale.z = bar_depth
        bar.color.r = r
        bar.color.g = g
        bar.color.b = b
        bar.color.a = 0.85
        bar.lifetime.sec = 2
        markers.append(bar)

        # 3. Action text on front face
        txt = Marker()
        txt.header.stamp = now
        txt.header.frame_id = frame_id
        txt.ns = "action_recognition"
        txt.id = id_base + 2
        txt.type = Marker.TEXT_VIEW_FACING
        txt.action = Marker.ADD
        txt.pose.position.x = float(centre[0])
        txt.pose.position.y = float(y0 - bar_height - 0.01)
        txt.pose.position.z = float(z0)
        txt.pose.orientation.w = 1.0
        txt.scale.z = 0.04
        txt.color.r = 1.0
        txt.color.g = 1.0
        txt.color.b = 1.0
        txt.color.a = 1.0
        txt.text = display_text
        txt.lifetime.sec = 2
        markers.append(txt)

        return markers


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────


def main(ros_args: Optional[List[str]] = None) -> None:
    if not _ROS_AVAILABLE:
        print("ERROR: rclpy not available. Run inside a ROS2 environment.")
        raise SystemExit(1)

    rclpy.init(args=ros_args)
    node = ActionRecognitionNode()
    with contextlib.suppress(KeyboardInterrupt):
        rclpy.spin(node)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
