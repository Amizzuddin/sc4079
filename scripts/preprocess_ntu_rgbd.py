#!/usr/bin/env python3
"""
scripts/preprocess_ntu_rgbd.py
===============================
Converts NTU RGB+D 60 raw depth PNG images into per-sequence ``.npz``
point cloud files that the ``NTU60NpzDataset`` expects for training.

NTU RGB+D directory layout (after extraction)
----------------------------------------------
::

    nturgbd_depth_s001/
      S001C001P001R001A001/
        MDepth-00000001.png
        MDepth-00000002.png
        ...
      S001C001P001R001A002/
        ...
    nturgbd_depth_s002/
      ...

The depth images are captured with a Kinect v2 sensor at 512×424 px.

Output layout (compatible with NTU60NpzDataset)
------------------------------------------------
::

    output_dir/
      S001C001P001R001A001.npz   (key='data', ragged array of point clouds)
      S001C001P001R001A002.npz
      ...
    ntu60.list                   (meta file: "<name> <num_frames>" per line)

Each ``.npz`` stores a NumPy object array under key ``data`` where
``data[i]`` is an (M_i, 3) float32 point cloud for frame *i*
(M_i varies per frame).

Usage
-----
::

    python scripts/preprocess_ntu_rgbd.py \\
        --input_dir /path/to/nturgbd_depth_s001 \\
        --output_dir /path/to/ntu60npz \\
        --num_cpu 8

If the raw data is split across multiple ``nturgbd_depth_s*`` folders,
run the script once per folder (or pass a parent) — existing files in
``output_dir`` are skipped by default.  Pass ``--overwrite`` to
regenerate everything.

After processing **all** folders, generate a single meta list::

    python scripts/preprocess_ntu_rgbd.py \\
        --output_dir /path/to/ntu60npz \\
        --meta_only

Camera intrinsics
-----------------
Kinect v2 defaults (NTU RGB+D standard):
  * Resolution : 512 × 424
  * Focal length : 365.456 px  (365.456 is the commonly cited value;
    the UST-SSM reference code uses 280 — we default to 365.456 for
    better accuracy but accept ``--focal`` to match the reference)
  * Principal point : (W/2, H/2)

Set ``--focal 280`` to replicate the exact preprocessing from the
UST-SSM authors' ``depth2point4ntu120.py``.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import os
import sys
from glob import glob
from pathlib import Path

import cv2
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# ── Kinect v2 defaults ───────────────────────────────────────────────────────
DEFAULT_W = 512
DEFAULT_H = 424
DEFAULT_FOCAL = 365.456  # px  (use --focal 280 to match UST-SSM reference)


# ─────────────────────────────────────────────────────────────────────────────
# Core conversion
# ─────────────────────────────────────────────────────────────────────────────


def depth_png_to_pointcloud(
    depth: np.ndarray,
    focal: float,
    cx: float | None = None,
    cy: float | None = None,
    max_depth: float = 10_000.0,
) -> np.ndarray:
    """
    Back-project a depth image to a 3-D point cloud using pinhole model.

    Parameters
    ----------
    depth     : (H, W) uint16 or float — depth image in millimetres
    focal     : focal length in pixels
    cx, cy    : principal point (default: image centre)
    max_depth : ignore pixels deeper than this (mm)

    Returns
    -------
    points : (M, 3) float32 — valid 3-D points
    """
    H, W = depth.shape[:2]
    if cx is None:
        cx = W / 2.0
    if cy is None:
        cy = H / 2.0

    depth = depth.astype(np.float32)

    # Build pixel grids
    xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))

    # Mask valid pixels
    mask = (depth > 0) & (depth < max_depth)
    z = depth[mask]
    x = (xx[mask] - cx) / focal * z
    y = (yy[mask] - cy) / focal * z

    return np.stack([x, y, z], axis=-1).astype(np.float32)  # (M, 3)


def _load_depth(path: str) -> np.ndarray:
    """Load a single depth PNG as a 2-D numpy array."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot load: {path}")
    # Handle 8-bit images (some NTU extractions normalise to 8-bit)
    if img.dtype == np.uint8:
        img = img.astype(np.uint16) * 256
    return img


# ─────────────────────────────────────────────────────────────────────────────
# Per-sequence worker
# ─────────────────────────────────────────────────────────────────────────────


def process_sequence(args_tuple: tuple) -> str:
    """
    Convert one sequence directory of depth ONGs → single .npz file.

    Returns a status string: ``"OK <name> <num_frames>"`` or ``"FAIL ..."``.
    """
    seq_dir, output_dir, focal, max_depth, overwrite = args_tuple
    seq_name = os.path.basename(seq_dir)
    out_path = os.path.join(output_dir, seq_name + ".npz")

    if os.path.exists(out_path) and not overwrite:
        # Count frames from existing file for meta
        try:
            data = np.load(out_path, allow_pickle=True)["data"]
            return f"SKIP {seq_name} {len(data)}"
        except Exception:
            pass  # re-process if existing file is corrupt

    # Discover depth ONGs — NTU uses MDepth-*.png or Depth-*.png naming
    png_files = sorted(glob(os.path.join(seq_dir, "*.png")))
    if not png_files:
        return f"FAIL {seq_name}: no PNG files found"

    point_clouds: list[np.ndarray] = []
    for png_path in png_files:
        try:
            depth = _load_depth(png_path)
            pts = depth_png_to_pointcloud(depth, focal=focal, max_depth=max_depth)
            point_clouds.append(pts)
        except Exception as e:
            log.warning("Frame error in %s: %s", png_path, e)
            continue

    if len(point_clouds) == 0:
        return f"FAIL {seq_name}: all frames failed"

    # Save as ragged object array (same as UST-SSM reference)
    np.savez_compressed(
        out_path,
        data=np.array(point_clouds, dtype=object),
    )
    return f"OK   {seq_name} {len(point_clouds)}"


# ─────────────────────────────────────────────────────────────────────────────
# Meta list generation
# ─────────────────────────────────────────────────────────────────────────────


def generate_meta_list(output_dir: str, meta_path: str) -> None:
    """
    Scan ``output_dir`` for ``.npz`` files and write the meta list.

    Each line: ``<sequence_name> <num_frames>``
    """
    npz_files = sorted(glob(os.path.join(output_dir, "*.npz")))
    entries: list[str] = []
    for npz_path in npz_files:
        name = os.path.splitext(os.path.basename(npz_path))[0]
        try:
            data = np.load(npz_path, allow_pickle=True)["data"]
            entries.append(f"{name} {len(data)}")
        except Exception as e:
            log.warning("Cannot read %s: %s — skipping from meta list", npz_path, e)

    with open(meta_path, "w") as f:
        f.write("\n".join(entries) + "\n")

    # Quick stats
    actions = set()
    subjects = set()
    for entry in entries:
        name = entry.split()[0]
        if len(name) >= 17:
            subjects.add(int(name[9:12]))  # P###
            actions.add(int(name[-3:]))  # A###
    log.info(
        "Meta list written to %s: %d sequences, %d subjects, %d actions",
        meta_path,
        len(entries),
        len(subjects),
        len(actions),
    )


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess NTU RGB+D depth ONGs into .npz point clouds for NTU60NpzDataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input_dir",
        default="",
        help="Root directory containing NTU sequence folders "
        "(e.g. nturgbd_depth_s001/).  Each sub-folder "
        "should contain depth ONGs for one sequence.",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Output directory for .npz files",
    )
    parser.add_argument(
        "--focal",
        type=float,
        default=DEFAULT_FOCAL,
        help=f"Focal length in pixels (default: {DEFAULT_FOCAL}). " "Use 280 to match the UST-SSM reference.",
    )
    parser.add_argument(
        "--max_depth",
        type=float,
        default=10_000.0,
        help="Ignore depth pixels beyond this value in mm (default: 10000)",
    )
    parser.add_argument(
        "--num_cpu",
        type=int,
        default=8,
        help="Number of parallel workers (default: 8)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-process sequences even if .npz already exists",
    )
    parser.add_argument(
        "--meta_only",
        action="store_true",
        help="Only (re)generate the meta list file from existing .npz " "files — skip depth→point cloud conversion",
    )
    parser.add_argument(
        "--meta_path",
        default="",
        help="Path for the meta list file (default: <output_dir>/ntu60.list)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    meta_path = args.meta_path or str(output_dir / "ntu60.list")

    # ── Meta-only mode ────────────────────────────────────────────────────
    if args.meta_only:
        log.info("Meta-only mode — scanning %s for .npz files", output_dir)
        generate_meta_list(str(output_dir), meta_path)
        return

    # ── Validate input ────────────────────────────────────────────────────
    if not args.input_dir:
        parser.error("--input_dir is required (unless using --meta_only)")
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        log.error("Input directory does not exist: %s", input_dir)
        sys.exit(1)

    # ── Discover sequence directories ─────────────────────────────────────
    # NTU sequences are named S###C###P###R###A### (20 chars)
    # They may live directly under input_dir or in nturgbd_depth_s### sub-dirs
    seq_dirs: list[str] = []

    # Direct children (e.g. input_dir/S001C001P001R001A001/)
    for d in sorted(input_dir.iterdir()):
        if d.is_dir() and len(d.name) == 20 and d.name.startswith("S"):
            seq_dirs.append(str(d))

    # If nothing found, search one level deeper (nturgbd_depth_s###/S###.../)
    if not seq_dirs:
        for sub in sorted(input_dir.iterdir()):
            if sub.is_dir():
                for d in sorted(sub.iterdir()):
                    if d.is_dir() and len(d.name) == 20 and d.name.startswith("S"):
                        seq_dirs.append(str(d))

    if not seq_dirs:
        log.error(
            "No NTU sequence directories found in %s. " "Expected folders named like S001C001P001R001A001/",
            input_dir,
        )
        sys.exit(1)

    log.info("Found %d sequence directories in %s", len(seq_dirs), input_dir)
    log.info("Output: %s", output_dir)
    log.info("Focal length: %.1f px", args.focal)
    log.info("Workers: %d", args.num_cpu)

    # ── Process sequences in parallel ─────────────────────────────────────
    tasks = [(sd, str(output_dir), args.focal, args.max_depth, args.overwrite) for sd in seq_dirs]

    with multiprocessing.Pool(args.num_cpu) as pool:
        results = pool.map(process_sequence, tasks)

    # ── Summary ───────────────────────────────────────────────────────────
    ok = [r for r in results if r.startswith("OK")]
    skip = [r for r in results if r.startswith("SKIP")]
    fail = [r for r in results if r.startswith("FAIL")]

    for r in fail:
        log.warning(r)

    log.info(
        "Done: %d converted, %d skipped (existing), %d failed out of %d",
        len(ok),
        len(skip),
        len(fail),
        len(results),
    )

    # ── Generate meta list ────────────────────────────────────────────────
    generate_meta_list(str(output_dir), meta_path)


if __name__ == "__main__":
    main()
