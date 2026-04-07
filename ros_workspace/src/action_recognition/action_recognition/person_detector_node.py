#!/usr/bin/env python3
################################################################################
#  Filename:      action_recognition/person_detector_node.py                   #
#  Project:       Action Recognition                                           #
#  Created Date:  Monday, April 7th 2026                                       #
#  Description:   ROS2 node that detects persons in a PointCloud2 stream       #
#                 using geometric clustering (no ML model required).            #
#                 Publishes a TF frame and bounding box per detected person.    #
#  --------------------------------------------------------------------------- #
#  HISTORY:                                                                    #
#  Date         By    Comments                                                 #
#  ----------   ---   -------------------------------------------------------- #
#  2026-04-07         Initial implementation — Euclidean clustering            #
################################################################################
"""
person_detector_node.py
=======================
Geometric person detection from a PointCloud2 stream.

Pipeline
--------
  1. Voxel downsample (configurable leaf size) for speed.
  2. Ground plane removal — removes points below a Y-threshold or
     via simple RANSAC on the dominant horizontal plane.
  3. Euclidean clustering (pure NumPy, no scipy/sklearn).
  4. Filter clusters by human body dimensions (height, width, point count).
     Handles half-body (min height ~0.5 m).
  5. Publish per-person:
     - TF frame ``person_N`` (child of sensor frame)
     - ``/person_detection/persons`` JSON topic with bounding boxes
     - ``/person_detection/markers`` MarkerArray for RViz

Usage
-----
  ros2 run action_recognition person_detector -- \\
      --pointcloud_topic /camera/depth/color/points

  ros2 run action_recognition person_detector -- --help
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import time
from typing import List, Optional

import numpy as np

try:
    import rclpy
    from geometry_msgs.msg import Point, TransformStamped
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import String
    from tf2_ros import TransformBroadcaster
    from visualization_msgs.msg import Marker, MarkerArray

    _ROS_AVAILABLE = True
except ImportError:
    _ROS_AVAILABLE = False

log = logging.getLogger("person_detector")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Geometric Person Detection from PointCloud2",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--pointcloud_topic",
        default="/camera/depth/color/points",
        help="PointCloud2 input topic",
    )
    p.add_argument(
        "--detection_rate",
        type=float,
        default=5.0,
        help="Maximum detection rate (Hz)",
    )

    # Voxel / ground removal
    p.add_argument("--voxel_size", type=float, default=0.03, help="Voxel leaf size (metres)")
    p.add_argument(
        "--ground_height",
        type=float,
        default=0.10,
        help="Points with Y > (max_Y - ground_height) are ground (optical frame: Y down)",
    )

    # Clustering
    p.add_argument("--cluster_eps", type=float, default=0.08, help="Euclidean cluster distance (metres)")
    p.add_argument("--min_cluster_points", type=int, default=50, help="Minimum points per cluster")

    # Human dimension filters (metres)
    p.add_argument("--min_person_height", type=float, default=0.4, help="Min height to accept (half-body)")
    p.add_argument("--max_person_height", type=float, default=2.2, help="Max height to accept")
    p.add_argument("--min_person_width", type=float, default=0.15, help="Min width (X extent)")
    p.add_argument("--max_person_width", type=float, default=1.5, help="Max width (X extent)")
    p.add_argument("--max_persons", type=int, default=5, help="Maximum persons to track")

    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# PointCloud2 helpers (shared with inference_node)
# ─────────────────────────────────────────────────────────────────────────────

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


def pointcloud2_to_xyz(msg: "PointCloud2") -> np.ndarray:
    """Extract (M, 3) float32 XYZ from PointCloud2. Filters NaN/inf."""
    fields = {f.name: f for f in msg.fields}
    if "x" not in fields or "y" not in fields or "z" not in fields:
        raise ValueError(f"PointCloud2 missing x/y/z. Available: {list(fields.keys())}")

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

    valid = np.isfinite(xyz).all(axis=1)
    return xyz[valid]


# ─────────────────────────────────────────────────────────────────────────────
# Geometric processing (pure NumPy, no scipy/sklearn)
# ─────────────────────────────────────────────────────────────────────────────


def voxel_downsample(pts: np.ndarray, leaf: float) -> np.ndarray:
    """Voxel grid downsample — keep one point per voxel cell."""
    if pts.shape[0] == 0 or leaf <= 0:
        return pts
    keys = np.floor(pts / leaf).astype(np.int32)
    # Cantor-like hash for unique voxels
    _, idx = np.unique(
        keys[:, 0] * 73856093 + keys[:, 1] * 19349663 + keys[:, 2] * 83492791,
        return_index=True,
    )
    return pts[idx]


def remove_ground(
    pts: np.ndarray,
    ground_height: float = 0.10,
) -> np.ndarray:
    """
    Remove ground plane points.

    In the RealSense optical frame:  X=right, Y=down, Z=forward.
    The ground is at large positive Y values.
    We remove points whose Y > (90th percentile Y - ground_height margin),
    i.e. the bottom-most layer.
    """
    if pts.shape[0] == 0:
        return pts

    y = pts[:, 1]
    y_floor = float(np.percentile(y, 95))
    mask = y < (y_floor - ground_height)
    return pts[mask]


def euclidean_cluster(
    pts: np.ndarray,
    eps: float,
    min_points: int,
) -> list[np.ndarray]:
    """
    Euclidean clustering using a voxel-grid neighbour lookup.

    Pure NumPy implementation — no scipy/sklearn required.
    Uses a hash-grid for O(N) neighbour queries at cost of some missed
    border points (acceptable trade-off for speed on Xavier).

    Returns list of (K_i, 3) arrays, one per cluster.
    """
    if pts.shape[0] < min_points:
        return []

    n = pts.shape[0]
    # Assign each point to a grid cell
    cell = np.floor(pts / eps).astype(np.int64)

    # Build a mapping: cell_hash → list of point indices
    hashes = cell[:, 0] * 73856093 + cell[:, 1] * 19349663 + cell[:, 2] * 83492791
    order = np.argsort(hashes)
    sorted_h = hashes[order]

    # Find unique cells and their boundaries
    breaks = np.concatenate([[0], np.where(np.diff(sorted_h) != 0)[0] + 1, [n]])
    cell_to_pts: dict[int, np.ndarray] = {}
    for i in range(len(breaks) - 1):
        h = int(sorted_h[breaks[i]])
        cell_to_pts[h] = order[breaks[i] : breaks[i + 1]]

    # 26-connected neighbour offsets
    offsets = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                offsets.append(dx * 73856093 + dy * 19349663 + dz * 83492791)

    labels = np.full(n, -1, dtype=np.int32)
    cluster_id = 0

    for start_idx in range(n):
        if labels[start_idx] != -1:
            continue

        # BFS flood fill
        queue = [start_idx]
        labels[start_idx] = cluster_id
        head = 0

        while head < len(queue):
            pidx = queue[head]
            head += 1
            h = hashes[pidx]

            for off in offsets:
                nh = h + off
                if nh not in cell_to_pts:
                    continue
                neighbours = cell_to_pts[nh]
                for nidx in neighbours:
                    if labels[nidx] != -1:
                        continue
                    dist_sq = float(np.sum((pts[pidx] - pts[nidx]) ** 2))
                    if dist_sq <= eps * eps:
                        labels[nidx] = cluster_id
                        queue.append(nidx)

        if len(queue) >= min_points:
            cluster_id += 1
        else:
            # Too small — mark as noise
            for pidx in queue:
                labels[pidx] = -1

    clusters = []
    for cid in range(cluster_id):
        mask = labels == cid
        if mask.sum() >= min_points:
            clusters.append(pts[mask])

    return clusters


def filter_person_clusters(
    clusters: list[np.ndarray],
    min_height: float,
    max_height: float,
    min_width: float,
    max_width: float,
) -> list[dict]:
    """
    Filter clusters by human dimensions.

    In optical frame: X=right, Y=down, Z=forward.
    'Height' = extent along Y, 'width' = extent along X.

    Returns list of dicts with keys:
      points, centroid, bbox_min, bbox_max, height, width, depth
    """
    persons = []
    for pts in clusters:
        pt_min = pts.min(axis=0)
        pt_max = pts.max(axis=0)
        extent = pt_max - pt_min

        height = float(extent[1])  # Y axis
        width = float(extent[0])  # X axis
        depth = float(extent[2])  # Z axis

        if height < min_height or height > max_height:
            continue
        if width < min_width or width > max_width:
            continue

        centroid = pts.mean(axis=0)
        persons.append(
            {
                "points": pts,
                "centroid": centroid,
                "bbox_min": pt_min,
                "bbox_max": pt_max,
                "height": height,
                "width": width,
                "depth": depth,
            }
        )

    # Sort by depth (Z) so nearest person is first
    persons.sort(key=lambda p: p["centroid"][2])
    return persons


# ─────────────────────────────────────────────────────────────────────────────
# ROS2 Node
# ─────────────────────────────────────────────────────────────────────────────


class PersonDetectorNode(Node):  # type: ignore[misc]
    """Detect persons via geometric clustering on PointCloud2."""

    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("person_detector")

        self._args = args
        self._latest_xyz: Optional[np.ndarray] = None
        self._sensor_frame_id: str = "camera_link"

        # TF broadcaster
        self._tf_broadcaster = TransformBroadcaster(self)

        # Publishers
        self._pub_persons = self.create_publisher(String, "/person_detection/persons", 10)
        self._pub_markers = self.create_publisher(MarkerArray, "/person_detection/markers", 10)

        # Subscriber
        self._sub = self.create_subscription(
            PointCloud2,
            args.pointcloud_topic,
            self._on_pointcloud,
            qos_profile_sensor_data,
        )

        # Timer-driven detection
        timer_period = 1.0 / max(args.detection_rate, 0.1)
        self._timer = self.create_timer(timer_period, self._detect)

        self.get_logger().info(
            f"Person detector ready — topic={args.pointcloud_topic}, "
            f"rate={args.detection_rate:.1f} Hz, "
            f"eps={args.cluster_eps}, voxel={args.voxel_size}"
        )

    def _on_pointcloud(self, msg: "PointCloud2") -> None:
        """Cache latest point cloud."""
        try:
            self._latest_xyz = pointcloud2_to_xyz(msg)
            self._sensor_frame_id = msg.header.frame_id or "camera_link"
        except Exception as e:
            self.get_logger().warn(f"PointCloud2 parse error: {e}", throttle_duration_sec=5.0)

    def _detect(self) -> None:
        """Run detection pipeline on cached point cloud."""
        xyz = self._latest_xyz
        if xyz is None or xyz.shape[0] < 100:
            # Publish empty when no persons
            self._publish_empty()
            return

        t0 = time.monotonic()
        args = self._args

        # 1. Voxel downsample
        pts = voxel_downsample(xyz, args.voxel_size)

        # 2. Remove ground
        pts = remove_ground(pts, args.ground_height)
        if pts.shape[0] < args.min_cluster_points:
            self._publish_empty()
            return

        # 3. Euclidean cluster
        clusters = euclidean_cluster(pts, args.cluster_eps, args.min_cluster_points)

        # 4. Filter by human dimensions
        persons = filter_person_clusters(
            clusters,
            min_height=args.min_person_height,
            max_height=args.max_person_height,
            min_width=args.min_person_width,
            max_width=args.max_person_width,
        )

        # Limit to max_persons
        persons = persons[: args.max_persons]

        dt_ms = (time.monotonic() - t0) * 1000.0

        # 5. Publish
        if persons:
            self._publish_persons(persons, dt_ms)
        else:
            self._publish_empty()

    def _publish_empty(self) -> None:
        """Publish empty results + delete old markers."""
        msg = String()
        msg.data = json.dumps({"persons": [], "frame_id": self._sensor_frame_id})
        self._pub_persons.publish(msg)

        # Delete all person markers
        ma = MarkerArray()
        delete_marker = Marker()
        delete_marker.action = Marker.DELETEALL
        delete_marker.ns = "person_detection"
        ma.markers = [delete_marker]
        self._pub_markers.publish(ma)

    def _publish_persons(self, persons: list[dict], dt_ms: float) -> None:
        """Publish TF, JSON topic, and markers for each person."""
        now = self.get_clock().now().to_msg()
        frame_id = self._sensor_frame_id

        # ── TF + JSON ────────────────────────────────────────────────────────
        person_data = []
        for i, p in enumerate(persons):
            person_id = f"person_{i}"
            cx, cy, cz = float(p["centroid"][0]), float(p["centroid"][1]), float(p["centroid"][2])

            # Broadcast TF
            t = TransformStamped()
            t.header.stamp = now
            t.header.frame_id = frame_id
            t.child_frame_id = person_id
            t.transform.translation.x = cx
            t.transform.translation.y = cy
            t.transform.translation.z = cz
            t.transform.rotation.w = 1.0
            self._tf_broadcaster.sendTransform(t)

            person_data.append(
                {
                    "id": person_id,
                    "centroid": [cx, cy, cz],
                    "bbox_min": p["bbox_min"].tolist(),
                    "bbox_max": p["bbox_max"].tolist(),
                    "height": p["height"],
                    "width": p["width"],
                    "depth": p["depth"],
                    "num_points": int(p["points"].shape[0]),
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
        markers: list[Marker] = []
        # Colour palette for up to 5 persons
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

            x0 = float(pt_min[0] - margin)
            y0 = float(pt_min[1] - margin)
            z0 = float(pt_min[2] - margin)
            x1 = float(pt_max[0] + margin)
            y1 = float(pt_max[1] + margin)
            z1 = float(pt_max[2] + margin)

            # Wireframe box
            bbox = Marker()
            bbox.header.stamp = now
            bbox.header.frame_id = frame_id
            bbox.ns = "person_detection"
            bbox.id = i * 10
            bbox.type = Marker.LINE_LIST
            bbox.action = Marker.ADD
            bbox.pose.orientation.w = 1.0
            bbox.scale.x = 0.004
            bbox.color.r = r
            bbox.color.g = g
            bbox.color.b = b
            bbox.color.a = 0.8
            bbox.lifetime.sec = 1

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

            # Label text
            centre = (pt_min + pt_max) / 2.0
            txt = Marker()
            txt.header.stamp = now
            txt.header.frame_id = frame_id
            txt.ns = "person_detection"
            txt.id = i * 10 + 1
            txt.type = Marker.TEXT_VIEW_FACING
            txt.action = Marker.ADD
            txt.pose.position.x = float(centre[0])
            txt.pose.position.y = float(y0 - 0.05)
            txt.pose.position.z = float(z0)
            txt.pose.orientation.w = 1.0
            txt.scale.z = 0.04
            txt.color.r = 1.0
            txt.color.g = 1.0
            txt.color.b = 1.0
            txt.color.a = 1.0
            txt.text = f"person_{i}"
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

    args = parse_args()

    log.info(f"PointCloud topic : {args.pointcloud_topic}")
    log.info(f"Detection rate   : {args.detection_rate} Hz")
    log.info(f"Cluster eps      : {args.cluster_eps}")
    log.info(f"Person height    : {args.min_person_height}–{args.max_person_height} m")

    rclpy.init(args=ros_args)
    node = PersonDetectorNode(args)
    with contextlib.suppress(KeyboardInterrupt):
        rclpy.spin(node)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
