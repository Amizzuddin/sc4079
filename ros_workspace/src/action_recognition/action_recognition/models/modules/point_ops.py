"""
models/modules/point_ops.py
===========================
Pure-PyTorch PointNet++ sampling & grouping primitives.

Xavier constraints
------------------
* No custom CUDA extensions (avoids compilation headaches on CC 7.2).
* Uses torch.cdist / scatter for all neighbour ops.
* Intentionally keeps N_points small (≤ 512) to fit in 8 GB unified memory.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

# ─────────────────────────────────────────────────────────────────────────────
# Farthest Point Sampling
# ─────────────────────────────────────────────────────────────────────────────


def farthest_point_sample(xyz: Tensor, n_sample: int) -> Tensor:
    """
    Iterative FPS — pure PyTorch, GPU-compatible.

    Parameters
    ----------
    xyz      : (B, N, 3)
    n_sample : int

    Returns
    -------
    indices  : (B, n_sample)  LongTensor
    """
    B, N, _ = xyz.shape
    device = xyz.device

    centroids = torch.zeros(B, n_sample, dtype=torch.long, device=device)
    distance = torch.full((B, N), float("inf"), device=device)
    farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)

    for i in range(n_sample):
        centroids[:, i] = farthest
        # (B, 1, 3)
        centroid = xyz[torch.arange(B), farthest].unsqueeze(1)
        dist = ((xyz - centroid) ** 2).sum(dim=-1)  # (B, N)
        distance = torch.minimum(distance, dist)
        farthest = distance.argmax(dim=1)

    return centroids


def index_points(pts: Tensor, idx: Tensor) -> Tensor:
    """
    Gather point subsets.

    Parameters
    ----------
    pts : (B, N, C)
    idx : (B, S) or (B, S, K)

    Returns
    -------
    (B, S, C) or (B, S, K, C)
    """
    B = pts.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_idx = torch.arange(B, dtype=torch.long, device=pts.device).view(view_shape).repeat(repeat_shape)
    return pts[batch_idx, idx, :]


# ─────────────────────────────────────────────────────────────────────────────
# Ball Query
# ─────────────────────────────────────────────────────────────────────────────


def ball_query(xyz: Tensor, new_xyz: Tensor, radius: float, max_sample: int) -> Tensor:
    """
    Ball-query grouping — pure PyTorch.

    Parameters
    ----------
    xyz     : (B, N, 3) — all points
    new_xyz : (B, S, 3) — query centres
    radius  : float
    max_sample : int — max neighbours K

    Returns
    -------
    group_idx : (B, S, K)  — indices into xyz (repeated padding with first match)
    """
    B, N, _ = xyz.shape
    S = new_xyz.shape[1]
    device = xyz.device

    # (B, S, N)
    dist_sq = torch.cdist(new_xyz, xyz).pow(2)
    group_idx = torch.arange(N, device=device).view(1, 1, N).expand(B, S, N).clone()

    # Points outside radius → sentinel N
    group_idx[dist_sq > radius**2] = N

    # Sort so in-radius points come first
    group_idx, _ = group_idx.sort(dim=-1)
    group_idx = group_idx[:, :, :max_sample]  # (B, S, K)

    # Clamp sentinel: replace N with the first valid index
    first_valid = group_idx[:, :, 0:1].expand_as(group_idx)
    mask = group_idx == N
    group_idx = torch.where(mask, first_valid, group_idx)
    return group_idx


# ─────────────────────────────────────────────────────────────────────────────
# Set Abstraction Layer
# ─────────────────────────────────────────────────────────────────────────────


class SetAbstraction(nn.Module):
    """
    PointNet++ Set Abstraction (single-scale grouping).

    Reduces (B, N, C) → (B, n_point, out_dim).
    """

    def __init__(
        self,
        n_point: int,
        radius: float,
        n_sample: int,
        in_channel: int,
        mlp_dims: list[int],
    ) -> None:
        super().__init__()
        self.n_point = n_point
        self.radius = radius
        self.n_sample = n_sample

        layers: list[nn.Module] = []
        last_dim = in_channel + 3  # +3 for relative XYZ
        for out_dim in mlp_dims:
            layers += [
                nn.Conv2d(last_dim, out_dim, 1, bias=False),
                nn.BatchNorm2d(out_dim),
                nn.ReLU(inplace=False),
            ]
            last_dim = out_dim
        self.mlp = nn.Sequential(*layers)
        self.out_dim = last_dim

    def forward(self, xyz: Tensor, features: Tensor) -> tuple[Tensor, Tensor]:
        """
        Parameters
        ----------
        xyz      : (B, N, 3)
        features : (B, N, C)

        Returns
        -------
        new_xyz  : (B, n_point, 3)
        new_feat : (B, n_point, out_dim)
        """
        B, N, _ = xyz.shape

        fps_idx = farthest_point_sample(xyz, self.n_point)  # (B, S)
        new_xyz = index_points(xyz, fps_idx)  # (B, S, 3)

        group_idx = ball_query(xyz, new_xyz, self.radius, self.n_sample)  # (B, S, K)
        grouped_xyz = index_points(xyz, group_idx)  # (B, S, K, 3)
        grouped_xyz = grouped_xyz - new_xyz.unsqueeze(2)  # relative coords

        grouped_feat = index_points(features, group_idx)  # (B, S, K, C)
        # Concatenate relative XYZ and features
        x = torch.cat([grouped_xyz, grouped_feat], dim=-1)  # (B, S, K, C+3)

        # Conv2d expects (B, C, S, K)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.mlp(x)  # (B, out_dim, S, K)
        x = x.max(dim=-1)[0]  # (B, out_dim, S)
        new_feat = x.permute(0, 2, 1)  # (B, S, out_dim)

        return new_xyz, new_feat
