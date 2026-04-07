#!/bin/bash

# ════════════════════════════════════════════════════════════════════════════
# Convenience wrapper around scripts/train.py
#
# Run from the repository root inside the Docker container:
#   bash scripts/run_train.sh png   /data/depth_sequences
#   bash scripts/run_train.sh rosbag /data/bags/metadata.json
#
# The script auto-detects whether it is running on AGX Xavier (aarch64)
# and adjusts batch size and num_workers accordingly.
# ════════════════════════════════════════════════════════════════════════════

set -euo pipefail

SOURCE="${1:-png}"         # png | rosbag
DATA="${2:-}"              # data_path (png) or metadata.json (rosbag)
EXTRA_ARGS="${@:3}"        # pass-through any extra args

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

CONFIG="${REPO_ROOT}/scripts/configs/action_recognition.yaml"
OUTPUT="${REPO_ROOT}/checkpoints"

# ── Hardware detection ────────────────────────────────────────────────────────
ARCH=$(uname -m)
if [ "${ARCH}" = "aarch64" ]; then
    echo "▶ Detected AGX Xavier (aarch64) — using Xavier training profile"
    BATCH_SIZE=4
    NUM_WORKERS=2
    DEVICE="cuda"
else
    echo "▶ Detected PC/x86 — using standard training profile"
    BATCH_SIZE=16
    NUM_WORKERS=8
    DEVICE="cuda"
fi

# ── Source ROS2 (needed by RosbagDataset) ────────────────────────────────────
ROS_DISTRO="${ROS_DISTRO:-foxy}"
if [ -f "/opt/ros/${ROS_DISTRO}/setup.bash" ]; then
    # shellcheck source=/dev/null
    source "/opt/ros/${ROS_DISTRO}/setup.bash"
    echo "✔ Sourced /opt/ros/${ROS_DISTRO}/setup.bash"
fi

# Source built workspace if available
INSTALL_SETUP="${REPO_ROOT}/install/setup.bash"
if [ -f "${INSTALL_SETUP}" ]; then
    # shellcheck source=/dev/null
    source "${INSTALL_SETUP}"
fi

# ── Build command ────────────────────────────────────────────────────────────
CMD=(
    python3 "${SCRIPT_DIR}/train.py"
    --config    "${CONFIG}"
    --data_source "${SOURCE}"
    --output_dir "${OUTPUT}"
    --batch_size "${BATCH_SIZE}"
    --num_workers "${NUM_WORKERS}"
    --device    "${DEVICE}"
)

if [ "${SOURCE}" = "png" ]; then
    if [ -z "${DATA}" ]; then
        echo "Error: provide data_path as second argument for png source" >&2
        exit 1
    fi
    CMD+=(--data_path "${DATA}")
elif [ "${SOURCE}" = "rosbag" ]; then
    if [ -z "${DATA}" ]; then
        echo "Error: provide metadata.json path as second argument for rosbag source" >&2
        exit 1
    fi
    CMD+=(--rosbag_meta "${DATA}")
else
    echo "Error: unknown source '${SOURCE}'. Use 'png' or 'rosbag'." >&2
    exit 1
fi

# Append pass-through args
CMD+=( ${EXTRA_ARGS} )

echo ""
echo "════════════════════════════════════════════════════════"
echo " Command: ${CMD[*]}"
echo "════════════════════════════════════════════════════════"
echo ""

exec "${CMD[@]}"
