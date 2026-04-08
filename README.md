# pccds24_0075
3D LiDAR Point Cloud Recognition

# Project Details
- Allocation Details
![Allocation](/media/FYP_allocation.png)
- [Timeline](./references/timeline_schedule.pdf)
- [Research Topic](/references/research_topic.pdf)
- Research topic reproduce work references:
  - [Research topic Base](https://github.com/hehefan/PST-Transformer)
  - [Integration Model 1](https://github.com/LMD0311/PointMamba)
  - [Integration Model 2](https://github.com/SkyworkAI/PointCloudMamba)

---

## System Architecture

The system uses two ROS2 nodes that communicate over standard topics. They can run on **different machines** connected via ROS2 DDS multi-machine communication.

| Node | Runs on | Purpose |
|---|---|---|
| `person_detector` | **x86_64 dev machine** (recommended) or Xavier | YOLOv8 person detection on RGB + depth→3D bbox projection |
| `inference_node` | **NVIDIA Jetson AGX Xavier** (or x86_64) | UST-SSM action recognition on per-person point clouds |
| `image_decompressor` | x86_64 dev machine | Decompresses ROS2 compressed images for display |
| `camera_info_relay` | x86_64 dev machine | Relays CameraInfo from network topics |
| `model_training` | x86_64 dev machine (GPU) | Trains UST-SSM model on MSR-Action3D |

**Data flow:**

```
Xavier (camera)                         x86_64 (dev machine)
───────────────                         ────────────────────
RealSense D435                          image_decompressor
  ├─ /camera/color/image_raw ─────────► person_detector (YOLOv8)
  ├─ /camera/depth/image_rect_raw ───►    ├─ /person_detection/persons (JSON)
  └─ /camera/depth/color/points ──────►   └─ /person_detection/markers
                                             │
inference_node (UST-SSM) ◄───────────────────┘
  ├─ /action_recognition/result
  ├─ /action_recognition/scores
  └─ /action_recognition/marker
```

---

## Prerequisites

### On x86_64 dev machine
```bash
# ROS2 Foxy
pip install -r requirements.txt
```

### On NVIDIA Jetson AGX Xavier
```bash
# ROS2 Foxy (JetPack 5.1.x)
# PyTorch + torchvision (JetPack wheels)
# mamba-ssm (built from source for aarch64)
pip install -r requirements.txt
```

> **Note:** `open3d` only has x86_64 wheels — the platform marker in `requirements.txt`
> ensures it is skipped on aarch64 (Xavier). All other dependencies including
> `ultralytics` (YOLOv8) work on both platforms.

---

## Building

```bash
# From the workspace root
bash ./colcon_build.sh
```

This runs `colcon build --symlink-install` in `ros_workspace/` and sources the install overlay.

---

## Obtaining YOLOv8 Weights

The `person_detector` node requires a YOLOv8 model file. Ultralytics **auto-downloads** the weights on first run, but you can also download them manually:

| Model | Size | Speed (CPU) | Accuracy | Download |
|---|---|---|---|---|
| `yolov8n.pt` | 6.2 MB | ~6 ms | Good | [Download](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt) |
| `yolov8s.pt` | 21.5 MB | ~15 ms | Better | [Download](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt) |
| `yolov8m.pt` | 49.7 MB | ~40 ms | Best | [Download](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8m.pt) |

```bash
# Manual download (optional — ultralytics auto-downloads on first run)
wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt
```

Place the `.pt` file in the workspace root or pass the full path via the `yolo_model` parameter.

---

## Running the Nodes

### 1. Launch image handling (x86_64)

Decompresses image topics from the Xavier for local display and processing:

```bash
ros2 launch action_recognition image_handling.launch.py
```

### 2. Person detector (x86_64 recommended, Xavier supported)

Runs YOLOv8 on the RGB image to detect persons, then projects each 2D bounding box into 3D using the aligned depth image.

> **Why x86_64 is recommended:** Running YOLOv8 and UST-SSM simultaneously on
> Xavier competes for the same unified GPU memory (32 GB shared CPU+GPU) and can
> cause thermal throttling under sustained dual-model load. Offloading YOLO to
> the x86_64 machine gives Xavier 100% GPU headroom for UST-SSM inference.
>
> **Running on Xavier is supported.** Set `yolo_device` to `cpu` to keep the Xavier
> GPU free for UST-SSM. YOLOv8n on Xavier CPU runs at ~30–50 ms/frame (sufficient
> for 5 Hz detection):
> ```bash
> # Single-machine setup (everything on Xavier)
> ros2 run action_recognition person_detector --ros-args \
>     -p rgb_topic:=/camera/color/image_raw \
>     -p depth_topic:=/camera/depth/image_rect_raw \
>     -p yolo_device:=cpu
> ```

```bash
# Via launch file (recommended):
ros2 launch action_recognition person_detection.launch.py

# Or via ros2 run with parameter overrides:
ros2 run action_recognition person_detector --ros-args \
    -p rgb_topic:=/camera/color/image_raw/viz \
    -p depth_topic:=/camera/depth/image_rect_raw/viz \
    -p yolo_model:=yolov8n.pt \
    -p yolo_confidence:=0.5 \
    -p detection_rate:=5.0
```

#### `person_detector` Parameters

All parameters are set via `declare_parameter` / `get_parameter` (same pattern as `ImageDecompressor`). Override via launch file `parameters=[{...}]` or `ros2 run --ros-args -p name:=value`.

| Parameter | Default | Description |
|---|---|---|
| `rgb_topic` | `/camera/color/image_raw/viz` | RGB image topic (`sensor_msgs/Image`) |
| `depth_topic` | `/camera/depth/image_rect_raw/viz` | Aligned depth image topic (`16UC1` or `32FC1`) |
| `detection_rate` | `5.0` | Maximum detection frequency (Hz) |
| `yolo_model` | `yolov8n.pt` | YOLOv8 weights file (`yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`) |
| `yolo_confidence` | `0.5` | YOLO detection confidence threshold (0.0–1.0) |
| `yolo_device` | `cpu` | Inference device: `cpu`, `cuda`, or `cuda:0` |
| `max_persons` | `5` | Maximum number of persons to track |
| `fx` | `381.36` | Camera focal length X (pixels) — RealSense D435 at 640×480 |
| `fy` | `381.36` | Camera focal length Y (pixels) |
| `cx` | `320.5` | Camera principal point X (pixels) |
| `cy` | `240.5` | Camera principal point Y (pixels) |
| `depth_scale` | `0.001` | Depth value → metres (`0.001` for `16UC1` mm, `1.0` for `32FC1`) |
| `min_depth` | `0.3` | Minimum valid depth in metres (D435 hardware minimum) |
| `max_depth` | `4.0` | Maximum valid depth in metres |

#### Published Topics

| Topic | Type | Description |
|---|---|---|
| `/person_detection/persons` | `std_msgs/String` | JSON with per-person 3D bounding boxes |
| `/person_detection/markers` | `visualization_msgs/MarkerArray` | RViz wireframe boxes + labels |
| TF: `person_0`, `person_1`, ... | `tf2` | Per-person transform (centroid in sensor frame) |

### 3. Inference node (Xavier or x86_64)

Subscribes to person detections and PointCloud2 (or depth images). For each detected person, crops the scene point cloud to the person's 3D bounding box, buffers T frames, and runs the UST-SSM model. **Designed to run on Xavier** but also works on x86_64.

```bash
# Via launch file (recommended):
ros2 launch action_recognition action_recognition.launch.py

# Or via ros2 run with parameter overrides:
ros2 run action_recognition inference_node --ros-args \
    -p checkpoint_path:=./checkpoints/best.pth \
    -p input_mode:=pointcloud \
    -p pointcloud_topic:=/camera/depth/color/points \
    -p inference_rate:=2.0 \
    -p device:=cuda
```

#### `inference_node` Parameters

All parameters are set via `declare_parameter` / `get_parameter` (same pattern as `ImageDecompressor`). Override via launch file `parameters=[{...}]` or `ros2 run --ros-args -p name:=value`.

| Parameter | Default | Description |
|---|---|---|
| `checkpoint_path` | *(required)* | Path to trained `.pth` checkpoint file |
| `input_mode` | `pointcloud` | Input source: `pointcloud` (PointCloud2) or `depth` (Image 16UC1) |
| `pointcloud_topic` | `/camera/depth/color/points` | PointCloud2 topic (when `input_mode=pointcloud`) |
| `depth_topic` | `/camera/depth/image_rect_raw/viz` | Depth image topic (when `input_mode=depth`) |
| `confidence_threshold` | `0.3` | Minimum confidence to publish a prediction |
| `inference_rate` | `2.0` | Maximum inferences per second (Hz) |
| `device` | `cuda` | Inference device: `cuda` or `cpu` |

#### Published Topics

| Topic | Type | Description |
|---|---|---|
| `/action_recognition/result` | `std_msgs/String` | JSON: `{"person": "person_0", "action": "Punch", "confidence": 0.85}` |
| `/action_recognition/scores` | `std_msgs/String` | JSON: top-5 class scores per person |
| `/action_recognition/marker` | `visualization_msgs/MarkerArray` | AlphaAction-style 3D bbox + action label per person |

#### Subscribed Topics

| Topic | Type | Description |
|---|---|---|
| `/person_detection/persons` | `std_msgs/String` | JSON from `person_detector` (required) |
| PointCloud2 or depth Image | varies | Raw sensor data for point cloud extraction |

### 4. Model training (x86_64 with GPU)

See [scripts/README.md](./scripts/README.md) for full training guide.

```bash
ros2 run action_recognition model_training -- \
    --config ./config/action_recognition.yaml \
    --data_source png \
    --data_path /path/to/msr_action3d_png \
    --output_dir ./checkpoints \
    --device cuda
```

#### `model_training` Arguments

| Argument | Default | Description |
|---|---|---|
| `--config` | *(required)* | Path to YAML training config |
| `--data_source` | `png` | Data source type: `png` or `rosbag` |
| `--data_path` | `""` | Root directory for DepthPNGDataset |
| `--rosbag_meta` | `""` | `metadata.json` path for RosbagDataset |
| `--classes_yaml` | `""` | YAML file mapping class indices to human-readable names |
| `--val_split` | `0.2` | Validation split ratio |
| `--output_dir` | `./checkpoints` | Directory to save checkpoints and logs |
| `--resume` | `""` | Path to checkpoint to resume training from |
| `--epochs` | config value | Override number of epochs |
| `--batch_size` | config value | Override batch size |
| `--num_workers` | `4` | DataLoader worker threads |
| `--device` | `cuda` | Training device: `cuda` or `cpu` |
| `--seed` | `42` | Random seed for reproducibility |

---

## RViz Visualization

Open RViz on the x86_64 dev machine:

```bash
rviz2 -d development.rviz
```

Add these displays:
- **MarkerArray** → topic: `/person_detection/markers` (person bounding boxes)
- **MarkerArray** → topic: `/action_recognition/marker` (action labels + coloured boxes)
- **PointCloud2** → topic: `/camera/depth/color/points`
- **Image** → topic: `/camera/color/image_raw/viz`

---

## Quick Start (both machines)

```bash
# ─── On x86_64 dev machine ──────────────────────────────────────
# Terminal 1: Image handling
ros2 launch action_recognition image_handling.launch.py

# Terminal 2: Person detection (YOLOv8)
ros2 run action_recognition person_detector --ros-args \
    -p rgb_topic:=/camera/color/image_raw/viz \
    -p depth_topic:=/camera/depth/image_rect_raw/viz

# Terminal 3: RViz
rviz2 -d development.rviz

# ─── On Xavier (or same machine) ────────────────────────────────
# Terminal 4: Action recognition inference
ros2 run action_recognition inference_node --ros-args \
    -p checkpoint_path:=./checkpoints/best.pth \
    -p input_mode:=pointcloud \
    -p device:=cuda
```

---

## Monitoring

```bash
# Check person detections
ros2 topic echo /person_detection/persons

# Check action predictions
ros2 topic echo /action_recognition/result

# Check top-5 scores
ros2 topic echo /action_recognition/scores
```
