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

### 5.1 Prepare NTU RGB+D 60 Data

The training script expects pre-processed `.npz` point clouds (one per sequence) produced by the UST-SSM preprocessing pipeline.

```
ntu60npz2048/
  S001C001P001R001A001.npz
  S001C001P001R001A002.npz
  ...
```

Each `.npz` file contains a `data` key with shape `(T_full, N, 3)` — the full spatio-temporal point cloud for one sequence.

You also need a **meta list file** (e.g. `ntu60.list`) that lists one `.npz` filename per line:

```
S001C001P001R001A001.npz
S001C001P001R001A002.npz
...
```

The dataset uses the standard **NTU cross-subject** evaluation protocol:
- **Training subjects:** 1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38
- **Validation subjects:** all others

This split is applied automatically — no manual partitioning needed.

### 5.2 Run Fine-tuning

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

### 5.3 Transfer Learning Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--data_source ntu60` | — | Use NTU RGB+D 60 dataset |
| `--data_path` | *(required)* | Root directory containing `.npz` files |
| `--ntu_meta` | *(required)* | Path to the meta list file (one `.npz` filename per line) |
| `--classes_yaml` | — | Path to `dataset/config/ntu_rgbd_60_classes.yaml` for human-readable class names |
| `--finetune` | — | Path to pre-trained checkpoint (e.g. MSR best.pth). Loads backbone weights, skips head (shape mismatch 20→60 is handled automatically) |
| `--freeze_backbone` | `0` | Freeze backbone for N initial epochs (only head trains). Recommended: `5`–`10` for transfer learning |

### 5.4 What Happens Under the Hood

1. **Head replacement** — The model is built with `num_classes=60`. When loading the pre-trained checkpoint (20 classes), all backbone parameters that match in shape are copied. The 2-layer classification head is skipped (shape mismatch) and initialised randomly.

2. **Backbone freezing** — If `--freeze_backbone 5`, all non-head parameters have `requires_grad=False` for the first 5 epochs. Only the new head is trained. At epoch 6, the full model unfreezes for end-to-end fine-tuning.

3. **Cross-subject split** — The `NTU60NpzDataset` automatically assigns training/validation based on the subject ID embedded in each filename (e.g. `S001C001P001R001A001` → subject `P001` = subject 1 → training set).

### 5.5 Recommended Hyperparameters

| Setting | MSR-Action3D (base) | NTU Fine-tune |
|---------|---------------------|---------------|
| `epochs` | 50 | 50 |
| `batch_size` | 16 | 12 (larger dataset, more GPU memory) |
| `freeze_backbone` | 0 | 5–10 |
| `lr` | 0.001 | 0.001 (cosine annealed) |

> **Tip:** After fine-tuning, use the NTU checkpoint for inference by pointing `--checkpoint` to `./checkpoints/ntu60_finetune/best.pth` and updating `--classes_yaml` to `dataset/config/ntu_rgbd_60_classes.yaml`.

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

### Show all options

```bash
ros2 run action_recognition inference_node -- --help
```

### Point cloud input (default)

```bash
ros2 run action_recognition inference_node -- \
    --checkpoint ./checkpoints/best.pth \
    --pointcloud_topic /camera/depth/color/points \
    --confidence_threshold 0.3 \
    --inference_rate 2.0 \
    --device cuda
```

### Depth image input (fallback)

```bash
ros2 run action_recognition inference_node -- \
    --checkpoint ./checkpoints/best.pth \
    --input_mode depth \
    --depth_topic /camera/depth/image_rect_raw/viz
```

### With a recorded bag (offline testing)

In one terminal play the bag:
```bash
ros2 bag play /path/to/recorded_bag
```

In another terminal launch the image handling pipeline + inference:
```bash
ros2 launch action_recognition image_handling.launch.py &
ros2 run action_recognition inference_node -- \
    --checkpoint ./checkpoints/best.pth
```

### Published topics

| Topic | Type | Description |
|-------|------|-------------|
| `/action_recognition/result` | `std_msgs/String` | Predicted class name with confidence, e.g. `"forward_kick (0.87)"` |
| `/action_recognition/scores` | `std_msgs/String` | JSON with top-5 class scores for debugging |
| `/action_recognition/marker` | `visualization_msgs/MarkerArray` | RViz marker: dark panel + colour-coded action label + confidence bar |

The marker display is already configured in `development.rviz` — just open RViz with the config and it will show the **ActionRecognition** display automatically.

### Inference parameters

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
