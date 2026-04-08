# Model Training Guide

Step-by-step guide for training the UST-SSM action recognition model on **MSR-Action3D** and fine-tuning on **NTU RGB+D 60** for improved predictions.

---

## 1. Preprocess the Raw Dataset

The MSR-Action3D download provides `.bin` depth files. The `DepthPNGDataset` expects 16-bit PNG images in this layout:

```
data_dir/
  action_01/
    a01_s01_e01/
      frame_000.png
      frame_001.png
    a01_s01_e02/
      ...
  action_02/
    ...
  label_map.json
```

Run the preprocessing script:

```bash
python scripts/preprocess_msr_action3d.py \
    --input_dir /path/to/your/MSR-Action3D/Depth \
    --output_dir /path/to/msr_action3d_png \
    --num_cpu 8
```

This reads each `.bin` file, saves each frame as a 16-bit PNG, and auto-generates the `label_map.json` (20 action classes).

---

## 2. Build the ROS2 Workspace

If not already done:

```bash
bash ./colcon_build.sh
source ros_workspace/install/setup.bash
```

---

## 3. Train the Model

The package registers `model_training` as a console script. There are three ways to launch training:

### Option A — Wrapper script (auto-detects hardware)

```bash
bash scripts/train_model.sh png /path/to/msr_action3d_png
```

On `aarch64` (AGX Xavier) this automatically sets `--batch_size 4 --num_workers 2`.
On `x86_64` it uses `--batch_size 16 --num_workers 8`.

### Option B — ROS2 entry point

```bash
ros2 run action_recognition model_training \
    --config scripts/configs/action_recognition.yaml \
    --data_source png \
    --data_path /path/to/msr_action3d_png \
    --output_dir ./checkpoints \
    --batch_size 16 \
    --epochs 50
```

### Option C — Direct Python

```bash
python -m action_recognition.model_training \
    --config scripts/configs/action_recognition.yaml \
    --data_source png \
    --data_path /path/to/msr_action3d_png \
    --output_dir ./checkpoints
```

---

## 4. Resume from a Checkpoint

Append `--resume` to any of the commands above:

```bash
bash scripts/train_model.sh png /path/to/msr_action3d_png \
    --resume ./checkpoints/epoch_010.pth
```

---

## 5. Fine-tune on NTU RGB+D 60 (Transfer Learning)

MSR-Action3D is small (20 classes, ~567 sequences) and may yield poor real-world predictions. Fine-tuning on **NTU RGB+D 60** (60 classes, 56,880 sequences) dramatically improves accuracy by leveraging a much larger and more diverse dataset.

The workflow loads a pre-trained MSR-Action3D backbone, replaces the classification head for 60 classes, and optionally freezes the backbone for initial epochs so only the new head is trained.

### 5.1 Download NTU RGB+D 60

1. Request access and download the depth data from the [NTU RGB+D official page](https://rose1.ntu.edu.sg/dataset/actionRecognition/).
2. You will receive one or more archives (e.g. `nturgbd_depth_s001.zip` … `nturgbd_depth_s017.zip`).
3. Extract them so that each sequence directory sits under a common parent:

```
nturgbd_depth/
  nturgbd_depth_s001/
    S001C001P001R001A001/
      MDepth-00000001.png
      MDepth-00000002.png
      ...
    S001C001P001R001A002/
      ...
  nturgbd_depth_s002/
    ...
```

The depth images are 512 × 424 px captured by a Kinect v2 sensor.

### 5.2 Preprocess Depth ONGs → Point Cloud `.npz`

The training script (`NTU60NpzDataset`) expects pre-processed `.npz` point clouds — **not** raw ONGs. Each `.npz` stores a ragged NumPy object array under key `data`, where `data[i]` is an `(M_i, 3)` float32 point cloud for frame *i*.

Run the preprocessing script (once per extracted archive, or once on a parent containing all of them):

```bash
python scripts/preprocess_ntu_rgbd.py \
    --input_dir /path/to/nturgbd_depth \
    --output_dir /path/to/ntu60npz \
    --num_cpu 8
```

This will:
- Discover all `S###C###P###R###A###/` sequence directories (searches up to one level deep)
- Back-project each depth PNG to a 3-D point cloud using Kinect v2 intrinsics
- Save each sequence as a compressed `.npz` file
- Generate the meta list file `ntu60.list` in the output directory

**Skip already-processed sequences** — if re-run, files that already exist in `output_dir` are skipped automatically. Use `--overwrite` to force re-processing.

#### Preprocessing arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--input_dir` | *(required)* | Root directory containing NTU sequence folders |
| `--output_dir` | *(required)* | Where to write `.npz` files and `ntu60.list` |
| `--focal` | `365.456` | Kinect v2 focal length (px). Use `280` to match the UST-SSM reference exactly |
| `--max_depth` | `10000` | Ignore depth pixels beyond this value (mm) |
| `--num_cpu` | `8` | Parallel workers |
| `--overwrite` | off | Re-process even if `.npz` already exists |
| `--meta_only` | off | Only regenerate `ntu60.list` from existing `.npz` files (no conversion) |
| `--meta_path` | `<output_dir>/ntu60.list` | Custom path for the meta list file |

#### Processing multiple archives

If the NTU data is split across several `nturgbd_depth_s###` archives, you can either:

1. **Point to the parent** — the script searches one level deep:
   ```bash
   python scripts/preprocess_ntu_rgbd.py \
       --input_dir /path/to/nturgbd_depth \
       --output_dir /path/to/ntu60npz \
       --num_cpu 8
   ```

2. **Run per archive** — existing files are skipped, then regenerate the meta list:
   ```bash
   for s in /path/to/nturgbd_depth_s0*/; do
       python scripts/preprocess_ntu_rgbd.py \
           --input_dir "$s" \
           --output_dir /path/to/ntu60npz \
           --num_cpu 8
   done
   # Regenerate a single combined meta list
   python scripts/preprocess_ntu_rgbd.py \
       --output_dir /path/to/ntu60npz --meta_only
   ```

#### Output layout

```
ntu60npz/
  S001C001P001R001A001.npz
  S001C001P001R001A002.npz
  ...
  ntu60.list              ← meta file ("S001C001P001R001A001 120" per line)
```

The meta list format is `<sequence_name> <num_frames>` per line — compatible with `NTU60NpzDataset`.

### 5.3 Cross-subject Evaluation Protocol

The dataset uses the standard **NTU cross-subject** evaluation protocol:
- **Training subjects:** 1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38
- **Validation subjects:** all others

This split is applied automatically by `NTU60NpzDataset` based on the subject ID embedded in each filename (e.g. `S001C001P001R001A001` → `P001` = subject 1 → training set) — no manual partitioning needed.

### 5.4 Run Fine-tuning

First, train a base model on MSR-Action3D (Section 3), then fine-tune on NTU:

```bash
ros2 run action_recognition model_training -- \
    --config scripts/configs/action_recognition.yaml \
    --data_source ntu60 \
    --data_path /path/to/ntu60npz2048 \
    --ntu_meta /path/to/ntu60.list \
    --classes_yaml dataset/config/ntu_rgbd_60_classes.yaml \
    --finetune ./checkpoints/best.pth \
    --freeze_backbone 5 \
    --epochs 50 --batch_size 12 \
    --output_dir ./checkpoints/ntu60_finetune \
    --device cuda
```

Or via direct Python:

```bash
python -m action_recognition.model_training \
    --config scripts/configs/action_recognition.yaml \
    --data_source ntu60 \
    --data_path /path/to/ntu60npz2048 \
    --ntu_meta /path/to/ntu60.list \
    --classes_yaml dataset/config/ntu_rgbd_60_classes.yaml \
    --finetune ./checkpoints/best.pth \
    --freeze_backbone 5 \
    --epochs 50 --batch_size 12 \
    --output_dir ./checkpoints/ntu60_finetune
```

### 5.5 Transfer Learning Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--data_source ntu60` | — | Use NTU RGB+D 60 dataset |
| `--data_path` | *(required)* | Root directory containing `.npz` files |
| `--ntu_meta` | *(required)* | Path to the meta list file (one `.npz` filename per line) |
| `--classes_yaml` | — | Path to `dataset/config/ntu_rgbd_60_classes.yaml` for human-readable class names |
| `--finetune` | — | Path to pre-trained checkpoint (e.g. MSR best.pth). Loads backbone weights, skips head (shape mismatch 20→60 is handled automatically) |
| `--freeze_backbone` | `0` | Freeze backbone for N initial epochs (only head trains). Recommended: `5`–`10` for transfer learning |

### 5.6 What Happens Under the Hood

1. **Head replacement** — The model is built with `num_classes=60`. When loading the pre-trained checkpoint (20 classes), all backbone parameters that match in shape are copied. The 2-layer classification head is skipped (shape mismatch) and initialised randomly.

2. **Backbone freezing** — If `--freeze_backbone 5`, all non-head parameters have `requires_grad=False` for the first 5 epochs. Only the new head is trained. At epoch 6, the full model unfreezes for end-to-end fine-tuning.

3. **Cross-subject split** — The `NTU60NpzDataset` automatically assigns training/validation based on the subject ID embedded in each filename (e.g. `S001C001P001R001A001` → subject `P001` = subject 1 → training set).

### 5.7 Recommended Hyperparameters

| Setting | MSR-Action3D (base) | NTU Fine-tune |
|---------|---------------------|---------------|
| `epochs` | 50 | 50 |
| `batch_size` | 16 | 12 (larger dataset, more GPU memory) |
| `freeze_backbone` | 0 | 5–10 |
| `lr` | 0.001 | 0.001 (cosine annealed) |

> **Tip:** After fine-tuning, use the NTU checkpoint for inference by setting `checkpoint_path` to `./checkpoints/ntu60_finetune/best.pth` and updating `--classes_yaml` to `dataset/config/ntu_rgbd_60_classes.yaml`.

---

## Configuration

All training hyperparameters live in `scripts/configs/action_recognition.yaml`.
CLI flags `--epochs` and `--batch_size` override the YAML values.

| Key | Default | Description |
|-----|---------|-------------|
| `T` | 8 | Frames sampled per sequence |
| `N` | 512 | Points per frame |
| `d_model` | 128 | Token embedding dimension |
| `n_layers` | 4 | Number of Mamba SSM layers |
| `d_state` | 16 | Mamba SSM state size |
| `batch_size` | 16 | Batch size (use 4 on Xavier) |
| `epochs` | 50 | Total training epochs |
| `lr` | 0.001 | Initial learning rate (AdamW) |
| `weight_decay` | 0.0001 | L2 regularisation |
| `val_ratio` | 0.15 | Fraction of data for validation |
| `val_every` | 5 | Validate every N epochs |

`num_classes` is **auto-detected** from the dataset folder structure at runtime — no need to set it manually.

---

## Outputs

All outputs are saved to `--output_dir` (default `./checkpoints`):

| File | Description |
|------|-------------|
| `epoch_NNN.pth` | Checkpoint saved every `val_every` epochs |
| `best.pth` | Best model by validation accuracy |
| `config_resolved.yaml` | Full config used (with `num_classes` resolved) |
| `class_names.json` | Ordered list of class names |
| `tensorboard/` | TensorBoard logs (`tensorboard --logdir ./checkpoints/tensorboard`) |

---

## 6. Run Inference

After training, use the inference node to run the model on a live (or recorded) point cloud stream.

The node supports two input modes:
- **`pointcloud`** (default) — subscribes to `sensor_msgs/PointCloud2`
- **`depth`** — subscribes to `sensor_msgs/Image` (16UC1 depth) and back-projects to point clouds

### Show all parameters

```bash
# List all declared parameters:
ros2 run action_recognition inference_node --ros-args -p checkpoint_path:=./checkpoints/best.pth &
ros2 param list /action_recognition_inference
```

### Point cloud input (default)

```bash
ros2 run action_recognition inference_node --ros-args \
    -p checkpoint_path:=./checkpoints/best.pth \
    -p pointcloud_topic:=/camera/depth/color/points \
    -p confidence_threshold:=0.3 \
    -p inference_rate:=2.0 \
    -p device:=cuda
```

### Depth image input (fallback)

```bash
ros2 run action_recognition inference_node --ros-args \
    -p checkpoint_path:=./checkpoints/best.pth \
    -p input_mode:=depth \
    -p depth_topic:=/camera/depth/image_rect_raw/viz
```

### With a recorded bag (offline testing)

In one terminal play the bag:
```bash
ros2 bag play /path/to/recorded_bag
```

In another terminal launch the image handling pipeline + inference:
```bash
ros2 launch action_recognition image_handling.launch.py &
ros2 run action_recognition inference_node --ros-args \
    -p checkpoint_path:=./checkpoints/best.pth
```

### Published topics

| Topic | Type | Description |
|-------|------|-------------|
| `/action_recognition/result` | `std_msgs/String` | Predicted class name with confidence, e.g. `"forward_kick (0.87)"` |
| `/action_recognition/scores` | `std_msgs/String` | JSON with top-5 class scores for debugging |
| `/action_recognition/marker` | `visualization_msgs/MarkerArray` | RViz marker: dark panel + colour-coded action label + confidence bar |

The marker display is already configured in `development.rviz` — just open RViz with the config and it will show the **ActionRecognition** display automatically.

### Inference parameters

All parameters are set via ROS2 `declare_parameter` / `get_parameter`. Override via launch file `parameters=[{...}]` or `ros2 run --ros-args -p name:=value`.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `checkpoint_path` | *(required)* | Path to a trained `.pth` checkpoint |
| `input_mode` | `pointcloud` | `pointcloud` (PointCloud2) or `depth` (Image 16UC1) |
| `pointcloud_topic` | `/camera/depth/color/points` | PointCloud2 topic (pointcloud mode) |
| `depth_topic` | `/camera/depth/image_rect_raw/viz` | Depth image topic (depth mode) |
| `confidence_threshold` | `0.3` | Minimum confidence to publish a result |
| `inference_rate` | `2.0` | Maximum inferences per second |
| `device` | `cuda` | `cuda` or `cpu` (auto-falls back to CPU) |

### Monitor results

```bash
# Watch predictions
ros2 topic echo /action_recognition/result

# Watch detailed scores
ros2 topic echo /action_recognition/scores
```
