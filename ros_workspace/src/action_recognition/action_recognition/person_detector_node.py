#!/usr/bin/env python3
################################################################################
#  Filename:      action_recognition/person_detector_node.py                   #
#  Project:       Action Recognition                                           #
#  Created Date:  Monday, April 7th 2026                                       #
#  Description:   ROS2 node that detects persons using YOLOv8 on an RGB        #
#                 image stream, then projects 2D bounding boxes into 3D        #
#                 using an aligned depth image.                                #
#                 Publishes a TF frame and bounding box per detected person.    #
#  --------------------------------------------------------------------------- #
#  HISTORY:                                                                    #
#  Date         By    Comments                                                 #
#  ----------   ---   -------------------------------------------------------- #
#  2026-04-07         Initial implementation — Euclidean clustering            #
#  2026-04-07         Shape filters (planarity, depth, density)                #
#  2026-04-07         Rewrite: YOLOv8 RGB detection + depth→3D projection     #
################################################################################
"""
person_detector_node.py
=======================
Person detection using **YOLOv8** on an RGB image, with depth-based 3D
bounding box projection.

Pipeline
--------
  1. Subscribe to RGB image + aligned depth image.
  2. Run YOLOv8 on RGB to get 2D person bounding boxes (class 0 = person).
  3. For each 2D bbox, sample depth pixels within the box to compute a
     3D bounding box in the camera optical frame.
  4. Publish per-person:
     - TF frame ``person_N`` (child of sensor frame)
     - ``/person_detection/persons`` JSON topic with 3D bounding boxes
     - ``/person_detection/markers`` MarkerArray for RViz

This runs on the **x86_64 development machine** (not on Xavier).
The inference_node subscribes to ``/person_detection/persons`` and can
run on either machine.

Usage
-----
  ros2 launch action_recognition person_detection.launch.py

  # Or with parameter overrides:
  ros2 run action_recognition person_detector --ros-args \\
      -p rgb_topic:=/camera/color/image_raw/viz \\
      -p depth_topic:=/camera/depth/image_rect_raw/viz

  # Show all parameters:
  ros2 param list /person_detector
"""
from __future__ import annotations

import contextlib
import json
import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np

try:
    import rclpy
    from geometry_msgs.msg import Point, TransformStamped
    from rcl_interfaces.msg import ParameterDescriptor, ParameterType
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    from tf2_ros import TransformBroadcaster
    from visualization_msgs.msg import Marker, MarkerArray

    _ROS_AVAILABLE = True
except ImportError:
    _ROS_AVAILABLE = False

try:
    from ultralytics import YOLO

    _YOLO_AVAILABLE = True
except ImportError:
    _YOLO_AVAILABLE = False

log = logging.getLogger("person_detector")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


# ─────────────────────────────────────────────────────────────────────────────
# 2D → 3D projection helpers
# ─────────────────────────────────────────────────────────────────────────────


def bbox_2d_to_3d(
    depth: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    depth_scale: float,
    min_depth: float,
    max_depth: float,
) -> Optional[Dict[str, Any]]:
    """
    Project a 2D bounding box into a 3D axis-aligned bounding box.

    Uses the depth pixels within the 2D bbox to compute the full 3D
    extent of the person in the camera optical frame (X=right, Y=down,
    Z=forward).

    Parameters
    ----------
    depth : (H, W) depth image (uint16 mm or float32 m)
    x1, y1, x2, y2 : 2D bbox pixel coordinates (inclusive)
    fx, fy, cx, cy : camera intrinsics
    depth_scale : multiply depth to get metres
    min_depth, max_depth : valid depth range (metres)

    Returns
    -------
    dict with bbox_min, bbox_max, centroid, num_points  or None
    """
    # Clamp to image bounds
    h, w = depth.shape[:2]
    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = min(w - 1, int(x2))
    y2 = min(h - 1, int(y2))

    if x2 <= x1 or y2 <= y1:
        return None

    # Extract depth patch
    patch = depth[y1:y2, x1:x2].astype(np.float32) * depth_scale

    # Valid depth mask
    valid = (patch > min_depth) & (patch < max_depth)
    if valid.sum() < 10:
        return None

    # Get valid pixel coordinates and depths
    ys, xs = np.where(valid)
    zs = patch[valid]

    # Robust depth range: trim outliers using percentiles.
    # A person is a connected volume — remove background pixels that
    # leak into the 2D bbox (e.g. wall behind the person).
    z_median = float(np.median(zs))
    z_iqr = float(np.percentile(zs, 75) - np.percentile(zs, 25))
    z_lo = z_median - max(z_iqr * 2.0, 0.20)
    z_hi = z_median + max(z_iqr * 2.0, 0.20)
    depth_ok = (zs >= z_lo) & (zs <= z_hi)
    if depth_ok.sum() < 5:
        depth_ok = np.ones_like(depth_ok, dtype=bool)

    zs = zs[depth_ok]
    xs_img = (xs[depth_ok] + x1).astype(np.float32)
    ys_img = (ys[depth_ok] + y1).astype(np.float32)

    # Back-project to 3D (optical frame)
    x_3d = (xs_img - cx) * zs / fx
    y_3d = (ys_img - cy) * zs / fy
    z_3d = zs

    pts = np.stack([x_3d, y_3d, z_3d], axis=1)  # (K, 3)

    # Use full 2D bbox extent projected at the median depth for X/Y bounds.
    # This prevents the 3D box from being too narrow when depth is sparse
    # at the bbox edges.
    z_med = float(np.median(z_3d))
    x_left = (float(x1) - cx) * z_med / fx
    x_right = (float(x2) - cx) * z_med / fx
    y_top = (float(y1) - cy) * z_med / fy
    y_bottom = (float(y2) - cy) * z_med / fy

    # 3D bounding box — use the wider of (projected 2D bbox) and (actual 3D points)
    bbox_min = np.array(
        [
            min(x_left, float(np.percentile(x_3d, 2))),
            min(y_top, float(np.percentile(y_3d, 2))),
            float(np.percentile(z_3d, 5)),
        ],
        dtype=np.float32,
    )
    bbox_max = np.array(
        [
            max(x_right, float(np.percentile(x_3d, 98))),
            max(y_bottom, float(np.percentile(y_3d, 98))),
            float(np.percentile(z_3d, 95)),
        ],
        dtype=np.float32,
    )

    centroid = np.array(
        [float(np.mean(x_3d)), float(np.mean(y_3d)), z_med],
        dtype=np.float32,
    )

    extent = bbox_max - bbox_min
    return {
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "centroid": centroid,
        "height": float(extent[1]),
        "width": float(extent[0]),
        "depth": float(extent[2]),
        "num_points": int(pts.shape[0]),
        "confidence": 0.0,  # filled in by caller
    }


# ─────────────────────────────────────────────────────────────────────────────
# ROS2 Node
# ─────────────────────────────────────────────────────────────────────────────


class PersonDetectorNode(Node):  # type: ignore[misc]
    """YOLOv8 person detection with depth→3D bounding boxes."""

    def __init__(self) -> None:
        super().__init__("person_detector")

        self._sensor_frame_id: str = "camera_link"

        # ── Declare ROS2 parameters ──────────────────────────────────────────
        self.declare_parameter(
            "rgb_topic",
            "/camera/color/image_raw/viz",
            ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING,
                description="RGB image topic (sensor_msgs/Image)",
            ),
        )
        self.declare_parameter(
            "depth_topic",
            "/camera/depth/image_rect_raw/viz",
            ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING,
                description="Aligned depth image topic (sensor_msgs/Image, 16UC1 or 32FC1)",
            ),
        )
        self.declare_parameter(
            "detection_rate",
            5.0,
            ParameterDescriptor(
                type=ParameterType.PARAMETER_DOUBLE,
                description="Maximum detection rate (Hz)",
            ),
        )
        self.declare_parameter(
            "yolo_model",
            "yolov8n.pt",
            ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING,
                description="YOLOv8 model file (nano=fast, small/medium=accurate)",
            ),
        )
        self.declare_parameter(
            "yolo_confidence",
            0.5,
            ParameterDescriptor(
                type=ParameterType.PARAMETER_DOUBLE,
                description="YOLO detection confidence threshold",
            ),
        )
        self.declare_parameter(
            "yolo_device",
            "cpu",
            ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING,
                description="Device for YOLO inference: 'cpu', 'cuda', or 'cuda:0'",
            ),
        )
        self.declare_parameter(
            "max_persons",
            5,
            ParameterDescriptor(
                type=ParameterType.PARAMETER_INTEGER,
                description="Maximum persons to track",
            ),
        )
        self.declare_parameter(
            "fx",
            381.36,
            ParameterDescriptor(
                type=ParameterType.PARAMETER_DOUBLE,
                description="Focal length X (pixels)",
            ),
        )
        self.declare_parameter(
            "fy",
            381.36,
            ParameterDescriptor(
                type=ParameterType.PARAMETER_DOUBLE,
                description="Focal length Y (pixels)",
            ),
        )
        self.declare_parameter(
            "cx",
            320.5,
            ParameterDescriptor(
                type=ParameterType.PARAMETER_DOUBLE,
                description="Principal point X (pixels)",
            ),
        )
        self.declare_parameter(
            "cy",
            240.5,
            ParameterDescriptor(
                type=ParameterType.PARAMETER_DOUBLE,
                description="Principal point Y (pixels)",
            ),
        )
        self.declare_parameter(
            "depth_scale",
            0.001,
            ParameterDescriptor(
                type=ParameterType.PARAMETER_DOUBLE,
                description="Depth scale factor (0.001 for 16UC1 mm->m, 1.0 for 32FC1 in metres)",
            ),
        )
        self.declare_parameter(
            "min_depth",
            0.3,
            ParameterDescriptor(
                type=ParameterType.PARAMETER_DOUBLE,
                description="Minimum valid depth (metres)",
            ),
        )
        self.declare_parameter(
            "max_depth",
            4.0,
            ParameterDescriptor(
                type=ParameterType.PARAMETER_DOUBLE,
                description="Maximum valid depth (metres)",
            ),
        )

        # ── Read parameters ──────────────────────────────────────────────────
        rgb_topic = self.get_parameter("rgb_topic").value
        depth_topic = self.get_parameter("depth_topic").value
        detection_rate = self.get_parameter("detection_rate").value
        yolo_model = self.get_parameter("yolo_model").value
        self._yolo_conf = self.get_parameter("yolo_confidence").value
        self._yolo_device = self.get_parameter("yolo_device").value
        self._max_persons = self.get_parameter("max_persons").value
        self._fx = self.get_parameter("fx").value
        self._fy = self.get_parameter("fy").value
        self._cx = self.get_parameter("cx").value
        self._cy = self.get_parameter("cy").value
        self._depth_scale = self.get_parameter("depth_scale").value
        self._min_depth = self.get_parameter("min_depth").value
        self._max_depth = self.get_parameter("max_depth").value

        # ── Cached latest images ─────────────────────────────────────────────
        self._latest_rgb: Optional[np.ndarray] = None
        self._latest_depth: Optional[np.ndarray] = None
        self._depth_encoding: str = "16UC1"

        # ── Load YOLO model ──────────────────────────────────────────────────
        if not _YOLO_AVAILABLE:
            self.get_logger().fatal("ultralytics is not installed. " "Install with: pip install ultralytics")
            raise SystemExit(1)

        self.get_logger().info(f"Loading YOLO model: {yolo_model}")
        self._yolo = YOLO(yolo_model)
        self.get_logger().info(
            f"YOLO ready — model={yolo_model}, " f"conf={self._yolo_conf}, device={self._yolo_device}"
        )

        # ── TF broadcaster ───────────────────────────────────────────────────
        self._tf_broadcaster = TransformBroadcaster(self)

        # ── Publishers ───────────────────────────────────────────────────────
        self._pub_persons = self.create_publisher(String, "/person_detection/persons", 10)
        self._pub_markers = self.create_publisher(MarkerArray, "/person_detection/markers", 10)

        # ── Subscribers ──────────────────────────────────────────────────────
        self._sub_rgb = self.create_subscription(
            Image,
            rgb_topic,
            self._on_rgb,
            qos_profile_sensor_data,
        )
        self._sub_depth = self.create_subscription(
            Image,
            depth_topic,
            self._on_depth,
            qos_profile_sensor_data,
        )

        # ── Timer-driven detection ───────────────────────────────────────────
        timer_period = 1.0 / max(detection_rate, 0.1)
        self._timer = self.create_timer(timer_period, self._detect)

        self.get_logger().info(
            f"Person detector ready — " f"rgb={rgb_topic}, depth={depth_topic}, " f"rate={detection_rate:.1f} Hz"
        )

    # ── Image callbacks ──────────────────────────────────────────────────────

    def _on_rgb(self, msg: "Image") -> None:
        """Cache latest RGB image as numpy array."""
        try:
            h, w = msg.height, msg.width
            if msg.encoding in ("rgb8", "bgr8"):
                img = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w, 3)
                if msg.encoding == "rgb8":
                    img = img[:, :, ::-1].copy()  # RGB -> BGR for YOLO
                self._latest_rgb = img
            elif msg.encoding in ("rgba8", "bgra8"):
                img = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w, 4)
                if msg.encoding == "rgba8":
                    img = img[:, :, [2, 1, 0]].copy()  # RGBA -> BGR
                else:
                    img = img[:, :, :3].copy()  # BGRA -> BGR
                self._latest_rgb = img
            else:
                self.get_logger().warn(
                    f"Unsupported RGB encoding: {msg.encoding}",
                    throttle_duration_sec=10.0,
                )
                return
            self._sensor_frame_id = msg.header.frame_id or "camera_link"
        except Exception as e:
            self.get_logger().warn(f"RGB decode error: {e}", throttle_duration_sec=5.0)

    def _on_depth(self, msg: "Image") -> None:
        """Cache latest depth image as numpy array."""
        try:
            h, w = msg.height, msg.width
            if msg.encoding == "16UC1":
                self._latest_depth = np.frombuffer(msg.data, dtype=np.uint16).reshape(h, w)
                self._depth_encoding = "16UC1"
            elif msg.encoding == "32FC1":
                self._latest_depth = np.frombuffer(msg.data, dtype=np.float32).reshape(h, w)
                self._depth_encoding = "32FC1"
            else:
                self.get_logger().warn(
                    f"Unsupported depth encoding: {msg.encoding}",
                    throttle_duration_sec=10.0,
                )
                return
            self._sensor_frame_id = msg.header.frame_id or "camera_link"
        except Exception as e:
            self.get_logger().warn(f"Depth decode error: {e}", throttle_duration_sec=5.0)

    # ── Detection pipeline ───────────────────────────────────────────────────

    def _detect(self) -> None:
        """Run YOLOv8 on RGB, project detections to 3D via depth."""
        rgb = self._latest_rgb
        depth = self._latest_depth

        if rgb is None or depth is None:
            self._publish_empty()
            return

        t0 = time.monotonic()

        # Determine depth scale
        depth_scale = self._depth_scale
        if self._depth_encoding == "32FC1":
            depth_scale = 1.0  # already in metres

        # ── 1. Run YOLO ──────────────────────────────────────────────────────
        try:
            results = self._yolo.predict(
                rgb,
                conf=self._yolo_conf,
                classes=[0],  # class 0 = person in COCO
                verbose=False,
                device=self._yolo_device,
            )
        except Exception as e:
            self.get_logger().error(f"YOLO inference error: {e}", throttle_duration_sec=5.0)
            self._publish_empty()
            return

        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            self._publish_empty()
            return

        boxes = results[0].boxes

        # ── 2. Project each 2D bbox → 3D ─────────────────────────────────────
        persons: List[Dict[str, Any]] = []
        for i in range(len(boxes)):
            xyxy = boxes.xyxy[i].cpu().numpy()
            conf = float(boxes.conf[i].cpu().numpy())
            bx1, by1, bx2, by2 = xyxy

            result_3d = bbox_2d_to_3d(
                depth,
                int(bx1),
                int(by1),
                int(bx2),
                int(by2),
                fx=self._fx,
                fy=self._fy,
                cx=self._cx,
                cy=self._cy,
                depth_scale=depth_scale,
                min_depth=self._min_depth,
                max_depth=self._max_depth,
            )

            if result_3d is None:
                continue

            result_3d["confidence"] = conf
            result_3d["bbox_2d"] = [int(bx1), int(by1), int(bx2), int(by2)]
            persons.append(result_3d)

        # Sort by depth (nearest first), limit
        persons.sort(key=lambda p: float(p["centroid"][2]))
        persons = persons[: self._max_persons]

        dt_ms = (time.monotonic() - t0) * 1000.0

        if persons:
            self._publish_persons(persons, dt_ms)
        else:
            self._publish_empty()

    # ── Publishing ───────────────────────────────────────────────────────────

    def _publish_empty(self) -> None:
        """Publish empty results + delete old markers."""
        msg = String()
        msg.data = json.dumps({"persons": [], "frame_id": self._sensor_frame_id})
        self._pub_persons.publish(msg)

        ma = MarkerArray()
        delete_marker = Marker()
        delete_marker.action = Marker.DELETEALL
        delete_marker.ns = "person_detection"
        ma.markers = [delete_marker]
        self._pub_markers.publish(ma)

    def _publish_persons(self, persons: List[Dict[str, Any]], dt_ms: float) -> None:
        """Publish TF, JSON topic, and markers for each person."""
        now = self.get_clock().now().to_msg()
        frame_id = self._sensor_frame_id

        # ── TF + JSON ────────────────────────────────────────────────────────
        person_data: List[Dict[str, Any]] = []
        for i, p in enumerate(persons):
            person_id = f"person_{i}"
            centroid = p["centroid"]
            cx_val = float(centroid[0])
            cy_val = float(centroid[1])
            cz_val = float(centroid[2])

            # Broadcast TF
            t = TransformStamped()
            t.header.stamp = now
            t.header.frame_id = frame_id
            t.child_frame_id = person_id
            t.transform.translation.x = cx_val
            t.transform.translation.y = cy_val
            t.transform.translation.z = cz_val
            t.transform.rotation.w = 1.0
            self._tf_broadcaster.sendTransform(t)

            person_data.append(
                {
                    "id": person_id,
                    "centroid": [cx_val, cy_val, cz_val],
                    "bbox_min": p["bbox_min"].tolist(),
                    "bbox_max": p["bbox_max"].tolist(),
                    "height": p["height"],
                    "width": p["width"],
                    "depth": p["depth"],
                    "confidence": p["confidence"],
                    "num_points": p["num_points"],
                }
            )

        json_msg = String()
        json_msg.data = json.dumps(
            {
                "persons": person_data,
                "frame_id": frame_id,
                "detection_ms": round(dt_ms, 1),
            }
        )
        self._pub_persons.publish(json_msg)

        # ── Markers ──────────────────────────────────────────────────────────
        markers: List[Marker] = []
        colours = [
            (0.15, 0.85, 0.25),
            (0.2, 0.6, 1.0),
            (1.0, 0.85, 0.0),
            (1.0, 0.4, 0.2),
            (0.8, 0.3, 0.9),
        ]

        for i, p in enumerate(persons):
            r, g, b = colours[i % len(colours)]
            pt_min = p["bbox_min"]
            pt_max = p["bbox_max"]
            margin = 0.02

            mx0 = float(pt_min[0] - margin)
            my0 = float(pt_min[1] - margin)
            mz0 = float(pt_min[2] - margin)
            mx1 = float(pt_max[0] + margin)
            my1 = float(pt_max[1] + margin)
            mz1 = float(pt_max[2] + margin)

            # Wireframe box
            bbox_marker = Marker()
            bbox_marker.header.stamp = now
            bbox_marker.header.frame_id = frame_id
            bbox_marker.ns = "person_detection"
            bbox_marker.id = i * 10
            bbox_marker.type = Marker.LINE_LIST
            bbox_marker.action = Marker.ADD
            bbox_marker.pose.orientation.w = 1.0
            bbox_marker.scale.x = 0.004
            bbox_marker.color.r = r
            bbox_marker.color.g = g
            bbox_marker.color.b = b
            bbox_marker.color.a = 0.8
            bbox_marker.lifetime.sec = 1

            corners = [
                Point(x=mx0, y=my0, z=mz0),
                Point(x=mx1, y=my0, z=mz0),
                Point(x=mx1, y=my1, z=mz0),
                Point(x=mx0, y=my1, z=mz0),
                Point(x=mx0, y=my0, z=mz1),
                Point(x=mx1, y=my0, z=mz1),
                Point(x=mx1, y=my1, z=mz1),
                Point(x=mx0, y=my1, z=mz1),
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
                bbox_marker.points.append(corners[a_idx])
                bbox_marker.points.append(corners[b_idx])
            markers.append(bbox_marker)

            # Confidence + label text
            centre = (pt_min + pt_max) / 2.0
            conf_pct = p.get("confidence", 0.0)
            txt = Marker()
            txt.header.stamp = now
            txt.header.frame_id = frame_id
            txt.ns = "person_detection"
            txt.id = i * 10 + 1
            txt.type = Marker.TEXT_VIEW_FACING
            txt.action = Marker.ADD
            txt.pose.position.x = float(centre[0])
            txt.pose.position.y = float(my0 - 0.05)
            txt.pose.position.z = float(mz0)
            txt.pose.orientation.w = 1.0
            txt.scale.z = 0.04
            txt.color.r = 1.0
            txt.color.g = 1.0
            txt.color.b = 1.0
            txt.color.a = 1.0
            txt.text = f"person_{i}  {conf_pct:.0%}"
            txt.lifetime.sec = 1
            markers.append(txt)

        ma = MarkerArray()
        ma.markers = markers
        self._pub_markers.publish(ma)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────


def main(ros_args: Optional[List[str]] = None) -> None:
    if not _ROS_AVAILABLE:
        print("ERROR: rclpy not available. Run inside a ROS2 environment.")
        raise SystemExit(1)

    if not _YOLO_AVAILABLE:
        print(
            "ERROR: ultralytics not installed.\n"
            "Install with: pip install ultralytics\n"
            "This node runs on the x86_64 dev machine, not on Xavier."
        )
        raise SystemExit(1)

    rclpy.init(args=ros_args)
    node = PersonDetectorNode()
    with contextlib.suppress(KeyboardInterrupt):
        rclpy.spin(node)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
