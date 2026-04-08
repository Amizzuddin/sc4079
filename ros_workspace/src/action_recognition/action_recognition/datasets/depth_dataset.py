"""
datasets/depth_dataset.py
==========================
Dataset classes for training the UST-SSM model.

Three data sources are supported:
  1. DepthPNGDataset  — folders of depth .png sequences (standard offline use)
  2. RosbagDataset    — extracts depth images from ROS2 bag files
  3. NTU60NpzDataset  — NTU RGB+D 60 preprocessed .npz point clouds

All return (point_cloud_video, label) tensors compatible with the
USTSSM model.

Xavier constraints
------------------
* All preprocessing is pure NumPy — no open3d.
* Default num_points=512 keeps GPU memory manageable.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import torch
from action_recognition.utils.depth import CameraIntrinsics, depth_image_to_pointcloud, normalize_pointcloud
from torch.utils.data import Dataset

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────────────────────────────────────


def _load_depth_png(path: str | Path) -> np.ndarray:
    """Load a 16-bit or 8-bit depth PNG as uint16 numpy array."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot load depth image: {path}")
    if img.dtype == np.uint8:
        img = img.astype(np.uint16) * 256  # rough rescale
    return img  # (H, W) uint16


def _sample_frames(frames: list, T: int) -> list:
    """
    Uniformly sample exactly T frames from a list.
    Pads by repeating the last frame if len(frames) < T.
    """
    n = len(frames)
    if n == 0:
        raise ValueError("Empty frame list")
    if n >= T:
        idx = np.linspace(0, n - 1, T, dtype=int).tolist()
    else:
        idx = list(range(n)) + [n - 1] * (T - n)
    return [frames[i] for i in idx]


# ─────────────────────────────────────────────────────────────────────────────
# 1. Depth PNG Dataset
# ─────────────────────────────────────────────────────────────────────────────


class DepthPNGDataset(Dataset):
    """
    Dataset for depth image sequences stored as directories of PNG files.

    Expected directory layout
    -------------------------
    root/
      class_0/
        sequence_000/
          frame_000.png
          frame_001.png
          ...
        sequence_001/
          ...
      class_1/
        ...

    A label_map.json file in root/ maps class folder names to integer labels:
      {"class_0": 0, "class_1": 1, ...}

    If label_map.json does not exist it is auto-generated from sorted folder
    names and saved.

    Parameters
    ----------
    root        : str — path to dataset root
    T           : int — number of frames per sample
    num_points  : int — number of points per frame
    intrinsics  : CameraIntrinsics | None — camera model (default D435)
    augment     : bool — apply random jitter during training
    split       : 'train' | 'val' | 'test'
    val_ratio   : float — fraction of sequences reserved for val/test
    transform   : optional additional transform on the (T, N, 3) tensor
    """

    def __init__(
        self,
        root: str,
        T: int = 8,
        num_points: int = 512,
        intrinsics: Optional[CameraIntrinsics] = None,
        augment: bool = False,
        split: str = "train",
        val_ratio: float = 0.15,
        transform: Optional[Callable] = None,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.T = T
        self.num_points = num_points
        self.intrinsics = intrinsics or CameraIntrinsics.default_realsense_d435()
        self.augment = augment
        self.split = split
        self.transform = transform

        self.label_map = self._load_or_create_label_map()
        self.samples = self._discover_samples(val_ratio)
        log.info(
            "DepthPNGDataset [%s] — %d samples, %d classes",
            split,
            len(self.samples),
            len(self.label_map),
        )

    # ── Internal ──────────────────────────────────────────────────────────────

    def _load_or_create_label_map(self) -> dict[str, int]:
        map_path = self.root / "label_map.json"
        if map_path.exists():
            with open(map_path) as f:
                return json.load(f)
        # Auto-generate from sorted class folders
        class_dirs = sorted(d.name for d in self.root.iterdir() if d.is_dir() and not d.name.startswith("."))
        label_map = {c: i for i, c in enumerate(class_dirs)}
        with open(map_path, "w") as f:
            json.dump(label_map, f, indent=2)
        log.info("Created label_map.json at %s", map_path)
        return label_map

    def _discover_samples(self, val_ratio: float) -> list[tuple[Path, int]]:
        """Return list of (sequence_dir, label) for the current split."""
        all_samples: list[tuple[Path, int]] = []
        for class_name, label in self.label_map.items():
            class_dir = self.root / class_name
            if not class_dir.exists():
                continue
            seqs = sorted(class_dir.iterdir())
            all_samples.extend((s, label) for s in seqs if s.is_dir())

        # Deterministic split
        rng = np.random.default_rng(42)
        indices = rng.permutation(len(all_samples)).tolist()
        n_val = max(1, int(len(all_samples) * val_ratio))

        if self.split == "train":
            keep = indices[n_val:]
        elif self.split in ("val", "test"):
            keep = indices[:n_val]
        else:
            raise ValueError(f"Unknown split: {self.split}")

        return [all_samples[i] for i in keep]

    def _load_sequence(self, seq_dir: Path) -> torch.Tensor:
        """Load & preprocess one sequence → (T, N, 3)."""
        png_files = sorted(seq_dir.glob("*.png"))
        if not png_files:
            raise FileNotFoundError(f"No PNG files in {seq_dir}")

        png_files = _sample_frames(png_files, self.T)
        frames = []
        for f in png_files:
            depth = _load_depth_png(f)
            pts = depth_image_to_pointcloud(depth, self.intrinsics, self.num_points)
            pts = normalize_pointcloud(pts)
            frames.append(pts)

        return torch.from_numpy(np.stack(frames, axis=0))  # (T, N, 3)

    def _augment(self, pcv: torch.Tensor) -> torch.Tensor:
        """Simple data augmentation compatible with Xavier inference budget."""
        # Random rotation around Y axis
        theta = torch.rand(1).item() * 2 * np.pi
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        R = torch.tensor(
            [[cos_t, 0, sin_t], [0, 1, 0], [-sin_t, 0, cos_t]],
            dtype=torch.float32,
        )
        pcv = torch.einsum("tnc,dc->tnd", pcv, R)

        # Random jitter
        pcv += torch.randn_like(pcv) * 0.005
        return pcv

    # ── Dataset interface ─────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        seq_dir, label = self.samples[idx]
        pcv = self._load_sequence(seq_dir)  # (T, N, 3)

        if self.augment and self.split == "train":
            pcv = self._augment(pcv)

        if self.transform is not None:
            pcv = self.transform(pcv)

        return pcv, label

    @property
    def num_classes(self) -> int:
        return len(self.label_map)

    @property
    def class_names(self) -> list[str]:
        return [k for k, _ in sorted(self.label_map.items(), key=lambda x: x[1])]


# ─────────────────────────────────────────────────────────────────────────────
# 2. ROS2 Bag Dataset
# ─────────────────────────────────────────────────────────────────────────────


class RosbagDataset(Dataset):
    """
    Dataset that reads depth images from ROS2 bag files (.db3 / MCAP).

    The bag metadata JSON must be provided or auto-discovered:
      {
        "bags": [
          {"path": "/data/bags/bag_001", "label": 0},
          ...
        ],
        "class_names": ["walking", "waving", ...]
      }

    Alternatively pass `bag_dir` and `topic` and the class is discovered
    automatically from the bag directory structure (same layout as
    DepthPNGDataset — one sub-folder per class, one bag per sequence).

    Parameters
    ----------
    metadata_json : str — path to metadata JSON (see above)
    topic         : str — depth image topic (sensor_msgs/Image)
    T             : int — frames to sample per bag
    num_points    : int — points per frame
    intrinsics    : CameraIntrinsics | None
    split         : 'train' | 'val' | 'test'
    val_ratio     : float
    """

    def __init__(
        self,
        metadata_json: str,
        topic: str = "/camera/depth/image_rect_raw",
        T: int = 8,
        num_points: int = 512,
        intrinsics: Optional[CameraIntrinsics] = None,
        split: str = "train",
        val_ratio: float = 0.15,
        augment: bool = False,
    ) -> None:
        super().__init__()
        self.topic = topic
        self.T = T
        self.num_points = num_points
        self.intrinsics = intrinsics or CameraIntrinsics.default_realsense_d435()
        self.split = split
        self.augment = augment

        with open(metadata_json) as f:
            meta = json.load(f)

        self.class_names: list[str] = meta["class_names"]
        all_samples: list[tuple[str, int]] = [(entry["path"], entry["label"]) for entry in meta["bags"]]

        rng = np.random.default_rng(42)
        indices = rng.permutation(len(all_samples)).tolist()
        n_val = max(1, int(len(all_samples) * val_ratio))

        if split == "train":
            keep = indices[n_val:]
        else:
            keep = indices[:n_val]

        self.samples = [all_samples[i] for i in keep]
        log.info(
            "RosbagDataset [%s] — %d bags, %d classes",
            split,
            len(self.samples),
            len(self.class_names),
        )

    def _extract_frames_from_bag(self, bag_path: str) -> list[np.ndarray]:
        """
        Read depth images from a ROS2 bag using rosbag2_py.
        Returns a list of numpy depth arrays (H, W) uint16.
        """
        try:
            import rosbag2_py  # noqa: F401
            from rclpy.serialization import deserialize_message
            from sensor_msgs.msg import Image
        except ImportError as e:
            raise RuntimeError("rosbag2_py / rclpy not available. " "Run inside the ROS2 Docker container.") from e

        storage_options = rosbag2_py.StorageOptions(uri=bag_path, storage_id="sqlite3")
        converter_options = rosbag2_py.ConverterOptions("", "")
        reader = rosbag2_py.SequentialReader()
        reader.open(storage_options, converter_options)

        frames: list[np.ndarray] = []
        while reader.has_next():
            (topic, data, _ts) = reader.read_next()
            if topic != self.topic:
                continue
            msg: Image = deserialize_message(data, Image)
            arr = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width)
            frames.append(arr)

        return frames

    def _bag_to_pcv(self, bag_path: str) -> torch.Tensor:
        frames = self._extract_frames_from_bag(bag_path)
        frames = _sample_frames(frames, self.T)
        pts_list = []
        for d in frames:
            pts = depth_image_to_pointcloud(d, self.intrinsics, self.num_points)
            pts = normalize_pointcloud(pts)
            pts_list.append(pts)
        return torch.from_numpy(np.stack(pts_list, axis=0))  # (T, N, 3)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        bag_path, label = self.samples[idx]
        pcv = self._bag_to_pcv(bag_path)
        return pcv, label

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


# ─────────────────────────────────────────────────────────────────────────────
# 3. NTU RGB+D 60 NPZ Dataset
# ─────────────────────────────────────────────────────────────────────────────

# NTU RGB+D 60 cross-subject training subjects (standard protocol)
_NTU60_CROSS_SUBJECT_TRAIN = {1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38}


def _clip_normalize(clip: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    """Centroid-normalise a point cloud clip (T, N, 3) → zero-centred, unit-scale."""
    flat = clip.reshape(-1, 3)
    centroid = flat.mean(axis=0)
    flat = flat - centroid
    max_dist = float(np.sqrt((flat**2).sum(axis=1)).max())
    if max_dist < epsilon:
        max_dist = epsilon
    return (clip - centroid) / max_dist


class NTU60NpzDataset(Dataset):
    """
    Dataset for NTU RGB+D 60 preprocessed point clouds (.npz format).

    Expected layout (same as UST-SSM reference):
    ::

        data_path/
          S001C001P001R001A001.npz   (key='data', shape=(num_frames, N, 3))
          S001C001P001R001A002.npz
          ...

        meta_file  (text file, one line per sample):
          S001C001P001R001A001 120
          S001C001P001R001A002 95
          ...

    Uses the **cross-subject** evaluation protocol (20 training subjects).
    No skeleton data is required — only point clouds.

    Parameters
    ----------
    data_path       : str — root directory containing .npz point cloud files
    meta_file       : str — text file listing (filename, num_frames) per line
    T               : int — frames per clip (frames_per_clip)
    num_points      : int — points per frame (sub-sampled/padded to this)
    step            : int — step between frames when sampling a clip
    split           : 'train' | 'val'
    augment         : bool — random scaling for training
    val_ratio       : float — ignored (split follows cross-subject protocol)
    """

    def __init__(
        self,
        data_path: str,
        meta_file: str,
        T: int = 24,
        num_points: int = 2048,
        step: int = 2,
        split: str = "train",
        augment: bool = False,
        val_ratio: float = 0.0,  # unused — cross-subject split
    ) -> None:
        super().__init__()
        self.data_path = Path(data_path)
        self.T = T
        self.N = num_points
        self.step = step
        self.split = split
        self.augment = augment
        self.is_train = split == "train"

        self.videos: list[np.ndarray] = []
        self.labels: list[int] = []
        self.index_map: list[tuple[int, int]] = []

        index = 0
        with open(meta_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                name = parts[0]
                nframes = int(parts[1])

                # Parse subject ID from filename: S###C###P###R###A###
                #   S = setup, C = camera, P = performer (subject), R = replication, A = action
                subject = int(name[9:12])  # P### field
                in_train = subject in _NTU60_CROSS_SUBJECT_TRAIN

                if (self.is_train and not in_train) or (not self.is_train and in_train):
                    continue

                # Parse action label (1-indexed → 0-indexed)
                label = int(name[-3:]) - 1

                video_file = self.data_path / (name + ".npz")
                if not video_file.exists():
                    continue

                if nframes < self.T * self.step:
                    continue

                # Load video into memory
                try:
                    video = np.load(str(video_file), allow_pickle=True)["data"]
                except Exception:
                    log.warning("Failed to load %s — skipping", video_file)
                    continue

                self.videos.append(video)
                self.labels.append(label)

                # Generate clip start indices
                for t in range(0, nframes - self.step * (self.T - 1), self.step):
                    self.index_map.append((index, t))
                index += 1

        if len(self.labels) == 0:
            raise ValueError(
                f"No NTU60 data found for split={split}. " f"Check data_path={data_path} and meta_file={meta_file}"
            )

        self._num_classes = max(self.labels) + 1
        log.info(
            "NTU60NpzDataset [%s] — %d videos, %d clips, %d classes",
            split,
            len(self.videos),
            len(self.index_map),
            self._num_classes,
        )

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        index, t = self.index_map[idx]
        video = self.videos[index]
        label = self.labels[index]

        # Sample T frames with step
        clip = []
        for i in range(self.T):
            frame = video[t + i * self.step]
            # Sub-sample or pad to N points
            n = frame.shape[0]
            if n > self.N:
                r = np.random.choice(n, size=self.N, replace=False)
            else:
                repeat = self.N // n
                residue = self.N % n
                r = np.concatenate(
                    [np.arange(n) for _ in range(repeat)] + [np.random.choice(n, size=residue, replace=False)],
                    axis=0,
                )
            clip.append(frame[r, :])

        clip_arr = np.stack(clip, axis=0).astype(np.float32)  # (T, N, 3)

        # Scale (NTU npz point clouds are in mm×100, normalise)
        clip_arr = _clip_normalize(clip_arr)

        if self.augment and self.is_train:
            scales = np.random.uniform(0.9, 1.1, size=3).astype(np.float32)
            clip_arr = clip_arr * scales

        return torch.from_numpy(clip_arr), label

    @property
    def num_classes(self) -> int:
        return self._num_classes

    @property
    def class_names(self) -> list[str]:
        return [f"A{i+1:03d}" for i in range(self._num_classes)]
