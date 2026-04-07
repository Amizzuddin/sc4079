"""
utils/depth.py
====================
Depth-image utilities that run on AGX Xavier without open3d.

Supports two depth image sources that arise from the relay pipeline:

  Pipeline A (recommended for training & inference):
    RealSense → qos_relay (JPEG 8-bit) → [network] → image_decompressor → uint16 mm
                                                                               │
                                                             ┌─────────────────┘
                                                             ▼
                                                    depth_image_to_pointcloud()
                                                    (depth.dtype == uint16)

  Pipeline B (direct bag recording on Xavier, bypassing decompressor):
    bag → CompressedImage → depth_image_to_pointcloud(relay_depth_scale=40.0)
                                                    (depth.dtype == uint8)

The key rule
------------
  qos_relay sends:   img_8 = clip(depth_mm / depth_scale, 0, 255).astype(uint8)
  Inversion:         depth_mm = img_8 * depth_scale
  depth_scale is embedded in CompressedImage.format: "jpeg;depth_scale=40.0"
  image_decompressor reads that field and restores uint16 mm.

Training recommendation
-----------------------
  Record bags and pre-process with preprocess_rosbag.py which subscribes to
  the DECOMPRESSED topic (image_decompressor output, 16UC1) so all saved ONGs
  are uint16 millimetres — training sees exactly what inference sees.

All operations are pure NumPy / PyTorch — no open3d required.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import torch

# ─────────────────────────────────────────────────────────────────────────────
# Camera intrinsics
# ─────────────────────────────────────────────────────────────────────────────


class CameraIntrinsics:
    """Pinhole camera model intrinsics."""

    def __init__(
        self,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        depth_scale: float = 1000.0,  # raw value → metres (1000 for uint16 mm)
        min_depth: float = 0.1,  # metres
        max_depth: float = 5.0,  # metres (Xavier RAM budget)
    ) -> None:
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.depth_scale = depth_scale
        self.min_depth = min_depth
        self.max_depth = max_depth

    @classmethod
    def from_camera_info(cls, msg: Any) -> "CameraIntrinsics":
        """Construct from a sensor_msgs/CameraInfo ROS2 message."""
        K = msg.k
        return cls(fx=K[0], fy=K[4], cx=K[2], cy=K[5])

    @classmethod
    def default_realsense_d435(cls) -> "CameraIntrinsics":
        """Default Intel RealSense D435 640×480 intrinsics."""
        return cls(fx=381.36, fy=381.36, cx=320.5, cy=240.5)


# ─────────────────────────────────────────────────────────────────────────────
# Depth normalisation helpers
# ─────────────────────────────────────────────────────────────────────────────


def to_depth_metres(
    depth: np.ndarray,
    relay_depth_scale: Optional[float] = None,
) -> np.ndarray:
    """
    Convert a depth array to float32 metres regardless of its source dtype.

    dtype     source                           conversion
    -------   -------------------------------- ----------------------------------
    uint16    RealSense driver / decompressor  value / 1000 (mm → m)
    uint8     raw JPEG relay pixel             value * relay_depth_scale / 1000
    float32   32FC1 driver output              used as-is (already metres)

    Parameters
    ----------
    depth             : np.ndarray (H, W)
    relay_depth_scale : float | None
        Required only when depth.dtype == uint8 AND image_decompressor was
        bypassed.  Must match the depth_scale parameter in qos_relay.py.
        Raises ValueError if omitted for uint8 input.

    Returns
    -------
    np.ndarray float32, metres
    """
    if depth.dtype == np.uint16:
        # Standard path — decompressor already restored uint16 mm
        return depth.astype(np.float32) / 1000.0

    if depth.dtype == np.uint8:
        # Direct JPEG pixel path (image_decompressor bypassed)
        if relay_depth_scale is None:
            raise ValueError(
                "depth array is uint8 (raw JPEG pixel values) but "
                "relay_depth_scale is None.\n"
                "Recommended fix: subscribe to the image_decompressor output "
                "topic (16UC1) instead of the raw CompressedImage topic.\n"
                "Alternative: pass relay_depth_scale matching your qos_relay "
                "depth_scale parameter (default 40.0)."
            )
        depth_mm = depth.astype(np.float32) * relay_depth_scale
        return depth_mm / 1000.0

    if depth.dtype in (np.float32, np.float64):
        return depth.astype(np.float32)  # already metres

    raise ValueError(f"Unsupported depth dtype: {depth.dtype}")


# ─────────────────────────────────────────────────────────────────────────────
# Depth → Point cloud
# ─────────────────────────────────────────────────────────────────────────────


def depth_image_to_pointcloud(
    depth: np.ndarray,
    intrinsics: CameraIntrinsics,
    num_points: int = 512,
    random_seed: Optional[int] = None,
    relay_depth_scale: Optional[float] = None,
) -> np.ndarray:
    """
    Convert a depth image to a fixed-size point cloud.

    Accepts all depth formats produced by the pipeline:
      • uint16 mm   — raw driver or image_decompressor output  ← preferred
      • uint8       — raw JPEG pixel (relay_depth_scale required)
      • float32 m   — 32FC1 driver output

    Parameters
    ----------
    depth             : np.ndarray (H, W)
    intrinsics        : CameraIntrinsics
    num_points        : int (Xavier budget: 512)
    random_seed       : int | None
    relay_depth_scale : float | None — only for uint8 depth

    Returns
    -------
    np.ndarray (num_points, 3) float32, XYZ metres
    """
    depth_m = to_depth_metres(depth, relay_depth_scale)

    H, W = depth_m.shape
    v, u = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")

    Z = depth_m
    X = (u - intrinsics.cx) * Z / intrinsics.fx
    Y = (v - intrinsics.cy) * Z / intrinsics.fy

    valid = (Z > intrinsics.min_depth) & (Z < intrinsics.max_depth)
    X, Y, Z = X[valid], Y[valid], Z[valid]
    pts = np.stack([X, Y, Z], axis=-1).astype(np.float32)

    n_valid = pts.shape[0]
    if n_valid == 0:
        return np.zeros((num_points, 3), dtype=np.float32)

    rng = np.random.default_rng(random_seed)
    if n_valid >= num_points:
        idx = rng.choice(n_valid, num_points, replace=False)
    else:
        idx = np.concatenate([np.arange(n_valid), rng.choice(n_valid, num_points - n_valid, replace=True)])
    return pts[idx]


def normalize_pointcloud(pts: np.ndarray) -> np.ndarray:
    """
    Centre and scale a point cloud to fit in the unit sphere.
    Per-frame so the model is scale-invariant.
    """
    centroid = pts.mean(axis=0)
    pts = pts - centroid
    scale = np.linalg.norm(pts, axis=1).max()
    if scale > 1e-6:
        pts = pts / scale
    return pts


def depth_sequence_to_tensor(
    depth_frames: list[np.ndarray],
    intrinsics: CameraIntrinsics,
    num_points: int = 512,
    normalize: bool = True,
    relay_depth_scale: Optional[float] = None,
) -> torch.Tensor:
    """
    Convert a list of depth images to a point cloud video tensor (T, N, 3).
    """
    frames = []
    for d in depth_frames:
        pts = depth_image_to_pointcloud(
            d,
            intrinsics,
            num_points,
            relay_depth_scale=relay_depth_scale,
        )
        if normalize:
            pts = normalize_pointcloud(pts)
        frames.append(pts)
    return torch.from_numpy(np.stack(frames, axis=0))
