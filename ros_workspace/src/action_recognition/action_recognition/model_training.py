#!/usr/bin/env python3
"""
scripts/train.py
================
Training script for the UST-SSM action recognition model.

Supports two data sources:
  --data_source png   : DepthPNGDataset (folders of .png depth sequences)
  --data_source rosbag: RosbagDataset   (ROS2 bag files + metadata JSON)

Usage examples
--------------
# Train on PNG sequences (PC with RTX 4080):
  python scripts/train.py \\
      --config scripts/configs/action_recognition.yaml \\
      --data_source png \\
      --data_path /data/depth_sequences \\
      --classes_yaml dataset/config/msr_action3d_classes.yaml

# Train on ROS2 bags:
  python scripts/train.py \\
      --config scripts/configs/action_recognition.yaml \\
      --data_source rosbag \\
      --rosbag_meta /data/bags/metadata.json

# Resume from checkpoint:
  python scripts/train.py \\
      --config scripts/configs/action_recognition.yaml \\
      --data_source png \\
      --data_path /data/depth_sequences \\
      --resume /checkpoints/epoch_010.pth

Xavier note: use --batch_size 4 --num_workers 2 on the device itself.
             On PC use --batch_size 16 --num_workers 8.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from action_recognition.datasets import DepthPNGDataset, NTU60NpzDataset, RosbagDataset
from action_recognition.models import build_model
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

# ── Path setup (run from repo root or inside container) ───────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ros_workspace/src/action_recognition"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("train")


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train UST-SSM action recognition")

    p.add_argument("--config", required=True, help="Path to YAML config")
    p.add_argument("--data_source", default="png", choices=["png", "rosbag", "ntu60"], help="Data source type")
    p.add_argument("--data_path", default="", help="Root directory for DepthPNGDataset or NTU60NpzDataset")
    p.add_argument("--rosbag_meta", default="", help="metadata.json path for RosbagDataset")
    p.add_argument("--ntu_meta", default="", help="NTU60 meta list file (e.g. ntu60.list)")
    p.add_argument(
        "--depth_topic", default="/camera/depth/image_rect_raw", help="ROS2 depth topic (rosbag source only)"
    )

    p.add_argument(
        "--classes_yaml",
        default="",
        help="Path to classes YAML (e.g. dataset/config/msr_action3d_classes.yaml)",
    )
    p.add_argument("--output_dir", default="./checkpoints", help="Directory to save checkpoints and logs")
    p.add_argument("--resume", default="", help="Path to checkpoint to resume from (same num_classes)")
    p.add_argument(
        "--finetune",
        default="",
        help="Path to pre-trained checkpoint for transfer learning. "
        "Loads backbone weights, replaces classification head for new num_classes.",
    )
    p.add_argument(
        "--freeze_backbone",
        type=int,
        default=0,
        help="Freeze backbone (non-head) layers for this many initial epochs. "
        "0 = no freezing (end-to-end from start). Recommended: 5-10 for transfer learning.",
    )
    p.add_argument("--epochs", type=int, default=None, help="Override number of epochs from config")
    p.add_argument("--batch_size", type=int, default=None, help="Override batch size from config")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Training helpers
# ─────────────────────────────────────────────────────────────────────────────


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_datasets(
    args: argparse.Namespace, cfg: dict
) -> Tuple[DepthPNGDataset | RosbagDataset | NTU60NpzDataset, DepthPNGDataset | RosbagDataset | NTU60NpzDataset]:
    """Return (train_dataset, val_dataset)."""
    common = {
        "T": cfg["T"],
        "num_points": cfg["N"],
        "val_ratio": cfg.get("val_ratio", 0.15),
    }

    if args.data_source == "png":
        if not args.data_path:
            raise ValueError("--data_path required for png data source")
        train_ds = DepthPNGDataset(args.data_path, split="train", augment=True, **common)
        val_ds = DepthPNGDataset(args.data_path, split="val", augment=False, **common)
    elif args.data_source == "ntu60":
        if not args.data_path:
            raise ValueError("--data_path required for ntu60 data source")
        if not args.ntu_meta:
            raise ValueError("--ntu_meta required for ntu60 data source")
        ntu_common = {
            "T": cfg["T"],
            "num_points": cfg["N"],
            "step": cfg.get("clip_step", 2),
        }
        train_ds = NTU60NpzDataset(args.data_path, args.ntu_meta, split="train", augment=True, **ntu_common)
        val_ds = NTU60NpzDataset(args.data_path, args.ntu_meta, split="val", augment=False, **ntu_common)
    else:
        if not args.rosbag_meta:
            raise ValueError("--rosbag_meta required for rosbag data source")
        train_ds = RosbagDataset(args.rosbag_meta, topic=args.depth_topic, split="train", augment=True, **common)
        val_ds = RosbagDataset(args.rosbag_meta, topic=args.depth_topic, split="val", augment=False, **common)

    return train_ds, val_ds


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    writer: SummaryWriter,
) -> float:
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    t0 = time.time()

    for step, (pcv, labels) in enumerate(loader):
        pcv = pcv.to(device, non_blocking=True)  # (B, T, N, 3)
        labels = labels.to(device, non_blocking=True)  # (B,)

        optimizer.zero_grad(set_to_none=True)
        logits = model(pcv)  # (B, C)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_correct += (logits.argmax(1) == labels).sum().item()
        total_samples += bs

        if step % 20 == 0:
            elapsed = time.time() - t0
            log.info(
                f"Epoch {epoch} step {step}/{len(loader)} "
                f"loss={loss.item():.4f} "
                f"acc={total_correct/total_samples:.3f} "
                f"t={elapsed:.1f}s"
            )

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    writer.add_scalar("train/loss", avg_loss, epoch)
    writer.add_scalar("train/acc", avg_acc, epoch)
    return avg_loss


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    writer: SummaryWriter,
) -> tuple[float, float]:
    model.eval()
    total_loss, total_correct, total_samples = 0.0, 0, 0

    for pcv, labels in loader:
        pcv = pcv.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(pcv)
        loss = criterion(logits, labels)

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_correct += (logits.argmax(1) == labels).sum().item()
        total_samples += bs

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    writer.add_scalar("val/loss", avg_loss, epoch)
    writer.add_scalar("val/acc", avg_acc, epoch)
    log.info(f"Val epoch {epoch}: loss={avg_loss:.4f} acc={avg_acc:.3f}")
    return avg_loss, avg_acc


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    # Load config
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # CLI overrides
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size

    # Device
    if args.device == "cuda" and not torch.cuda.is_available():
        log.warning("CUDA not available — using CPU")
        args.device = "cpu"
    device = torch.device(args.device)
    log.info(f"Using device: {device}")

    # Output dir
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(out_dir / "tensorboard"))

    # Datasets & loaders
    train_ds, val_ds = build_datasets(args, cfg)
    cfg["num_classes"] = train_ds.num_classes

    log.info(f"Dataset: {len(train_ds)} train, {len(val_ds)} val, " f"{cfg['num_classes']} classes")

    # Save updated config (with num_classes resolved)
    with open(out_dir / "config_resolved.yaml", "w") as f:
        yaml.dump(cfg, f)

    # Load class names — prefer explicit YAML, fall back to dataset attribute
    class_names: list[str] = []
    if args.classes_yaml:
        with open(args.classes_yaml) as f:
            classes_cfg = yaml.safe_load(f)
        actions = classes_cfg.get("actions", {})
        # Sort by 1-based index and extract names
        class_names = [actions[k] for k in sorted(actions.keys())]
        log.info(f"Loaded {len(class_names)} class names from {args.classes_yaml}")
    if not class_names:
        class_names = getattr(train_ds, "class_names", [])
    if class_names:
        import json

        with open(out_dir / "class_names.json", "w") as f:
            json.dump(class_names, f, indent=2)
        log.info(f"Class names: {class_names}")

    batch_size = cfg.get("batch_size", 8)
    num_workers = args.num_workers

    # Pin memory only on CUDA + non-Xavier (unified memory on Xavier means
    # pin_memory can cause slowdowns)
    is_xavier = "aarch64" in os.uname().machine
    pin_mem = (device.type == "cuda") and (not is_xavier)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )

    # Model
    model = build_model(cfg).to(device)

    # ── Fine-tune: load pre-trained backbone, replace head ────────────────────
    if args.finetune:
        log.info(f"Fine-tuning from pre-trained checkpoint: {args.finetune}")
        ckpt = torch.load(args.finetune, map_location="cpu")
        pretrained_state = ckpt["model_state_dict"]
        src_cfg = ckpt.get("config", {})
        src_classes = src_cfg.get("num_classes", -1)
        log.info(f"Pre-trained model: {src_classes} classes → new model: {cfg['num_classes']} classes")

        # Load all weights that match in shape, skip head if class count differs
        model_state = model.state_dict()
        loaded, skipped = 0, 0
        for k, v in pretrained_state.items():
            if k in model_state and v.shape == model_state[k].shape:
                model_state[k] = v
                loaded += 1
            else:
                skipped += 1
                log.info(f"  skip (shape mismatch): {k}")
        model.load_state_dict(model_state)
        log.info(f"  Loaded {loaded} params, skipped {skipped} (head replaced for new classes)")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Model parameters: {n_params:,}")

    # Optimiser & scheduler
    lr = cfg.get("lr", 1e-3)
    weight_decay = cfg.get("weight_decay", 1e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    epochs = cfg.get("epochs", 50)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Resume
    start_epoch = 1
    best_val_acc = 0.0
    if args.resume:
        log.info(f"Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val_acc = ckpt.get("best_val_acc", 0.0)
        log.info(f"Resumed at epoch {start_epoch}, best_val_acc={best_val_acc:.3f}")

    # Training loop
    for epoch in range(start_epoch, epochs + 1):
        # ── Backbone freeze/unfreeze for transfer learning ────────────────────
        if args.finetune and args.freeze_backbone > 0:
            if epoch == start_epoch and epoch <= args.freeze_backbone:
                # Freeze everything except the classification head
                for name, param in model.named_parameters():
                    if "head" not in name:
                        param.requires_grad = False
                n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                log.info(
                    f"Backbone FROZEN for epochs 1–{args.freeze_backbone} "
                    f"({n_trainable:,} trainable params — head only)"
                )
            elif epoch == args.freeze_backbone + 1:
                # Unfreeze all parameters
                for param in model.parameters():
                    param.requires_grad = True
                n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                log.info(f"Backbone UNFROZEN — {n_trainable:,} trainable params (end-to-end)")

        log.info(f"─── Epoch {epoch}/{epochs}  lr={scheduler.get_last_lr()[0]:.6f} ───")
        train_one_epoch(model, train_loader, optimizer, criterion, device, epoch, writer)

        if epoch % cfg.get("val_every", 5) == 0 or epoch == epochs:
            val_loss, val_acc = evaluate(model, val_loader, criterion, device, epoch, writer)

            # Save checkpoint
            ckpt = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "best_val_acc": best_val_acc,
                "config": cfg,
            }
            ckpt_path = out_dir / f"epoch_{epoch:03d}.pth"
            torch.save(ckpt, ckpt_path)
            log.info(f"Saved checkpoint: {ckpt_path}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_path = out_dir / "best.pth"
                torch.save(ckpt, best_path)
                log.info(f"★ New best val_acc={best_val_acc:.3f} → {best_path}")

        scheduler.step()

    writer.close()
    log.info(f"Training complete. Best val_acc={best_val_acc:.3f}")


if __name__ == "__main__":
    main()
