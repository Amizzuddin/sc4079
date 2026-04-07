#!/usr/bin/env python3
"""
scripts/preprocess_msr_action3d.py
===================================
Converts the MSR-Action3D raw depth binary files into the PNG directory
layout expected by DepthPNGDataset.

MSR-Action3D file naming convention
------------------------------------
  a{ACTION}_s{SUBJECT}_e{INSTANCE}_sdepth.bin
  e.g. a01_s01_e01_sdepth.bin  →  action 1, subject 1, execution 1

Each .bin contains:
  [num_frames (uint32)] [width (uint32)] [height (uint32)] [depth data (uint32×N)]

Output layout (compatible with DepthPNGDataset)
-----------------------------------------------
  output_dir/
    action_01/
      a01_s01_e01/
        frame_000.png  (16-bit depth PNG)
        frame_001.png
        ...
      a01_s01_e02/
        ...
    action_02/
      ...
    label_map.json         ← class name → integer label

Usage
-----
  python scripts/preprocess_msr_action3d.py \
      --input_dir /path/to/MSR-Action3D/Depth \
      --output_dir /path/to/msr_action3d_png \
      --num_cpu 8
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import struct
from pathlib import Path

import cv2
import numpy as np
import yaml

# ── Load action class mapping from YAML ──────────────────────────────────────
_REPO_ROOT = Path(os.path.dirname(os.path.abspath(__file__))).parent
_CLASSES_YAML = _REPO_ROOT / "dataset" / "config" / "msr_action3d_classes.yaml"


def _load_action_names() -> list:
    """Load MSR-Action3D action names from the shared YAML config."""
    with open(_CLASSES_YAML) as f:
        data = yaml.safe_load(f)
    actions = data["actions"]
    # Return as a list indexed 0..N-1 (action indices in YAML are 1-based)
    max_idx = max(actions.keys())
    return [actions.get(i + 1, f"action_{i + 1:02d}") for i in range(max_idx)]


MSR_ACTION_NAMES = _load_action_names()


def read_depth_bin(filepath: str) -> np.ndarray:
    """
    Read an MSR-Action3D depth .bin file.

    Returns
    -------
    depth : np.ndarray of shape (num_frames, height, width), dtype uint32
    """
    with open(filepath, "rb") as f:
        num_frames = struct.unpack("<L", f.read(4))[0]
        width = struct.unpack("<L", f.read(4))[0]
        height = struct.unpack("<L", f.read(4))[0]
        raw = f.read()

    depth = np.array(
        struct.unpack(f"{num_frames * height * width}I", raw),
        dtype=np.uint32,
    ).reshape(num_frames, height, width)
    return depth


def process_one_file(args_tuple: tuple) -> str:
    """Process a single .bin file → directory of 16-bit ONGs."""
    filepath, output_dir = args_tuple
    filename = os.path.basename(filepath)
    stem = filename.replace("_sdepth.bin", "")

    # Parse action index from filename: a{NN}_s{NN}_e{NN}
    parts = stem.split("_")
    action_idx = int(parts[0][1:])  # 1-based
    if action_idx <= len(MSR_ACTION_NAMES):
        class_name = MSR_ACTION_NAMES[action_idx - 1]
    else:
        class_name = f"action_{action_idx:02d}"

    # Create output directory
    seq_dir = os.path.join(output_dir, class_name, stem)
    os.makedirs(seq_dir, exist_ok=True)

    try:
        depth = read_depth_bin(filepath)
    except Exception as e:
        return f"FAIL {filename}: {e}"

    for i in range(depth.shape[0]):
        frame = depth[i]
        # Clamp to uint16 range (max 65535 mm ≈ 65 m, plenty for indoor)
        frame_u16 = np.clip(frame, 0, 65535).astype(np.uint16)
        out_path = os.path.join(seq_dir, f"frame_{i:03d}.png")
        cv2.imwrite(out_path, frame_u16)

    return f"OK   {filename}: {depth.shape[0]} frames → {seq_dir}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert MSR-Action3D depth .bin files to PNG sequences")
    parser.add_argument(
        "--input_dir",
        required=True,
        help="Directory containing the MSR-Action3D .bin depth files",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Output directory for PNG sequences (DepthPNGDataset layout)",
    )
    parser.add_argument(
        "--num_cpu",
        type=int,
        default=8,
        help="Number of parallel workers (default: 8)",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Discover .bin files
    bin_files = sorted(input_dir.glob("*_sdepth.bin"))
    if not bin_files:
        # Maybe they extracted the .rar and the files are in a sub-folder
        bin_files = sorted(input_dir.rglob("*_sdepth.bin"))
    if not bin_files:
        print(f"ERROR: No *_sdepth.bin files found in {input_dir}")
        print("Make sure you extracted the MSR-Action3D Depth.rar archive.")
        return

    print(f"Found {len(bin_files)} depth sequences in {input_dir}")
    print(f"Output directory: {output_dir}")

    # Process in parallel
    tasks = [(str(f), str(output_dir)) for f in bin_files]
    with multiprocessing.Pool(args.num_cpu) as pool:
        results = pool.map(process_one_file, tasks)

    for r in results:
        print(r)

    # Create label_map.json (required by DepthPNGDataset)
    # Scan output_dir for class folders
    class_dirs = sorted(d.name for d in output_dir.iterdir() if d.is_dir() and not d.name.startswith("."))
    label_map = {name: i for i, name in enumerate(class_dirs)}

    map_path = output_dir / "label_map.json"
    with open(map_path, "w") as f:
        json.dump(label_map, f, indent=2)

    print(f"\nCreated {map_path} with {len(label_map)} classes:")
    for name, idx in label_map.items():
        print(f"  {idx:2d}: {name}")

    ok_count = sum(1 for r in results if r.startswith("OK"))
    fail_count = sum(1 for r in results if r.startswith("FAIL"))
    print(f"\nDone: {ok_count} succeeded, {fail_count} failed out of {len(results)} files.")


if __name__ == "__main__":
    main()
