"""
models/ust_ssm.py
=================
UST-SSM: Unified Spatio-Temporal State Space Model for point cloud video
action recognition.

Based on:
  "UST-SSM: Unified Spatio-Temporal State Space Models for
   Point Cloud Video Modeling" (ICCV 2025)
  https://github.com/wangzy01/UST-SSM

Adaptations for AGX Xavier (CC 7.2, 8 GB unified memory, JetPack 5.1.x)
------------------------------------------------------------------------
* No triton dependency.
* bfloat16 removed — float32 only (Volta architecture).
* Default hyper-params tuned to fit 8 GB:
    T=8, N=512, d_model=128, n_layers=4, d_state=16
* Pure-PyTorch PointNet++ (no custom CUDA ext required).
* Temporal Interaction Sampling uses simple strided indexing instead of
  deformable attention to reduce VRAM.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from .modules.mamba_block import MambaEncoder
from .modules.point_ops import SetAbstraction

# ─────────────────────────────────────────────────────────────────────────────
# Spatial-Temporal Selection Scanning (STSS)
# ─────────────────────────────────────────────────────────────────────────────


class SpatialTemporalSelectionScanning(nn.Module):
    """
    Reorganises the (T × N) point tokens into semantic-aware 1-D sequences
    via prompt-guided clustering.

    Simplified implementation (Xavier budget):
      1. Compute a lightweight prompt vector per frame via mean pooling.
      2. Score each token against the prompt.
      3. Sort tokens by score to create a semantic sequence.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.prompt_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=False),
            nn.Linear(d_model, d_model),
        )
        self.score_proj = nn.Linear(d_model * 2, 1)

    def forward(self, tokens: Tensor) -> Tensor:
        """
        Parameters
        ----------
        tokens : (B, T*N, d_model) — flattened spatio-temporal tokens

        Returns
        -------
        sorted_tokens : (B, T*N, d_model) — reordered for SSM scanning
        """
        B, L, D = tokens.shape

        # Global prompt: mean over all tokens
        prompt = self.prompt_mlp(tokens.mean(dim=1, keepdim=True))  # (B, 1, D)
        prompt_exp = prompt.expand(B, L, D)  # (B, L, D)

        # Score each token
        scores = self.score_proj(torch.cat([tokens, prompt_exp], dim=-1)).squeeze(-1)  # (B, L)

        # Sort by descending score
        sort_idx = scores.argsort(dim=-1, descending=True)  # (B, L)
        sorted_tokens = tokens.gather(1, sort_idx.unsqueeze(-1).expand(B, L, D))
        return sorted_tokens


# ─────────────────────────────────────────────────────────────────────────────
# Spatio-Temporal Structure Aggregation (STSA)
# ─────────────────────────────────────────────────────────────────────────────


class SpatioTemporalStructureAggregation(nn.Module):
    """
    Compensates for missing 4-D geometric details by aggregating local
    spatio-temporal neighbourhoods with a lightweight 3-D convolution.

    Xavier note: kernel=(3,1,1) keeps compute small while covering time.
    """

    def __init__(self, d_model: int, T: int, N: int) -> None:
        super().__init__()
        self.T = T
        self.N = N
        self.conv = nn.Sequential(
            nn.Conv3d(
                d_model, d_model, kernel_size=(3, 1, 1), padding=(1, 0, 0), groups=d_model, bias=False
            ),  # depthwise temporal
            nn.Conv3d(d_model, d_model, kernel_size=1, bias=False),
            nn.BatchNorm3d(d_model),
            nn.ReLU(inplace=False),
        )

    def forward(self, tokens: Tensor) -> Tensor:
        """
        Parameters
        ----------
        tokens : (B, T*N, d_model)

        Returns
        -------
        (B, T*N, d_model)
        """
        B, L, D = tokens.shape
        # Reshape to (B, D, T, N, 1) — treat points as a 1-D spatial dim
        x = tokens.view(B, self.T, self.N, D)
        x = x.permute(0, 3, 1, 2).unsqueeze(-1)  # (B, D, T, N, 1)
        x = self.conv(x)
        x = x.squeeze(-1).permute(0, 2, 3, 1)  # (B, T, N, D)
        return x.reshape(B, L, D)


# ─────────────────────────────────────────────────────────────────────────────
# Temporal Interaction Sampling (TIS)
# ─────────────────────────────────────────────────────────────────────────────


class TemporalInteractionSampling(nn.Module):
    """
    Enhances fine-grained temporal dependencies by interleaving non-anchor
    frames into the sequence, effectively expanding the temporal receptive field.

    Xavier-friendly: implemented as deterministic index interleaving + a
    lightweight cross-attention between anchor and non-anchor tokens.
    """

    def __init__(self, d_model: int, num_heads: int = 4) -> None:
        super().__init__()
        # Ensure num_heads divides d_model
        while d_model % num_heads != 0:
            num_heads = max(1, num_heads - 1)
        self.attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True, dropout=0.0)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens: Tensor, T: int, N: int) -> Tensor:
        """
        Parameters
        ----------
        tokens : (B, T*N, d_model)
        T      : number of frames
        N      : points per frame

        Returns
        -------
        (B, T*N, d_model)
        """
        B, L, D = tokens.shape
        tokens_3d = tokens.view(B, T, N, D)

        # Anchor: even frames; non-anchor: odd frames
        anchor = tokens_3d[:, 0::2].reshape(B, -1, D)  # (B, T_a*N, D)
        non_anchor = tokens_3d[:, 1::2].reshape(B, -1, D)  # (B, T_na*N, D)

        if non_anchor.shape[1] == 0:
            return tokens  # only 1 frame — no interaction needed

        # Cross-attention: anchor queries non-anchor
        enhanced, _ = self.attn(anchor, non_anchor, non_anchor)
        anchor = self.norm(anchor + enhanced)

        # Write back (clone to avoid in-place modification of a view)
        out = tokens_3d.clone()
        out[:, 0::2] = anchor.view(B, -1, N, D)
        return out.reshape(B, L, D)


# ─────────────────────────────────────────────────────────────────────────────
# UST-SSM
# ─────────────────────────────────────────────────────────────────────────────


class USTSSM(nn.Module):
    """
    Unified Spatio-Temporal SSM for depth-image action recognition.

    Input pipeline
    --------------
    Depth images → point cloud frames (T × N × 3)
       → PointNet++ per-frame feature extraction
       → token flattening (T*N, d_model)
       → STSS reordering
       → MambaEncoder
       → STSA aggregation
       → TIS temporal interaction
       → global average pool → MLP head → logits

    Default parameters are tuned for AGX Xavier:
      T=8, N=512, d_model=128, n_layers=4

    Parameters
    ----------
    num_classes  : int — number of action classes
    T            : int — temporal window (frames)
    N            : int — points per frame (after FPS)
    d_model      : int — token embedding dimension
    n_layers     : int — number of Mamba layers
    d_state      : int — Mamba SSM state size
    sa_radii     : list[float] — set-abstraction ball-query radii
    sa_n_samples : list[int]  — neighbours per SA layer
    """

    def __init__(
        self,
        num_classes: int,
        T: int = 8,
        N: int = 512,
        d_model: int = 128,
        n_layers: int = 4,
        d_state: int = 16,
        sa_radii: list[float] | None = None,
        sa_n_samples: list[int] | None = None,
    ) -> None:
        super().__init__()

        self.T = T
        self.N = N
        self.d_model = d_model

        # ── Per-frame point cloud encoder (PointNet++ SA) ────────────────────
        if sa_radii is None:
            sa_radii = [0.1, 0.2]
        if sa_n_samples is None:
            sa_n_samples = [16, 16]

        # SA1: (B, N, 3) → (B, N//2, 64)
        self.sa1 = SetAbstraction(
            n_point=N // 2,
            radius=sa_radii[0],
            n_sample=sa_n_samples[0],
            in_channel=0,  # raw XYZ only (no colour/intensity)
            mlp_dims=[32, 32, 64],
        )
        # SA2: (B, N//2, 64) → (B, N//4, d_model)
        self.sa2 = SetAbstraction(
            n_point=N // 4,
            radius=sa_radii[1],
            n_sample=sa_n_samples[1],
            in_channel=64,
            mlp_dims=[64, 64, d_model],
        )

        # After SA2 we have N_tok = N//4 tokens per frame
        self.N_tok = N // 4

        # ── Token projection ─────────────────────────────────────────────────
        self.token_proj = nn.Sequential(
            nn.Linear(d_model + 3, d_model),  # +3 for SA2 XYZ
            nn.LayerNorm(d_model),
        )

        # ── STSS ─────────────────────────────────────────────────────────────
        self.stss = SpatialTemporalSelectionScanning(d_model)

        # ── Mamba SSM encoder ─────────────────────────────────────────────────
        self.mamba_enc = MambaEncoder(
            d_model=d_model,
            num_layers=n_layers,
            d_state=d_state,
            d_conv=4,
            expand=2,
        )

        # ── STSA ─────────────────────────────────────────────────────────────
        self.stsa = SpatioTemporalStructureAggregation(d_model, T, self.N_tok)

        # ── TIS ──────────────────────────────────────────────────────────────
        self.tis = TemporalInteractionSampling(d_model)

        # ── Classification head ───────────────────────────────────────────────
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=False),
            nn.Dropout(0.3),
            nn.Linear(d_model, num_classes),
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _encode_frame(self, xyz: Tensor) -> tuple[Tensor, Tensor]:
        """
        Encode a single batch of frames: (B, N, 3) → (B, N_tok, d_model).

        Returns (new_xyz, features).
        """
        B, N, _ = xyz.shape
        # Initial features are zeros (raw XYZ only)
        feat0 = torch.zeros(B, N, 0, device=xyz.device)

        # SA layers expect features — pass empty for first layer
        xyz1, feat1 = self.sa1(xyz, feat0 if feat0.shape[-1] > 0 else torch.zeros(B, N, 3, device=xyz.device))

        # SA1 receives relative XYZ as features in our SetAbstraction impl.
        # Pass feat1 to SA2.
        xyz2, feat2 = self.sa2(xyz1, feat1)
        return xyz2, feat2

    # ── Forward ──────────────────────────────────────────────────────────────

    def forward(self, pcv: Tensor) -> Tensor:
        """
        Parameters
        ----------
        pcv : (B, T, N, 3)  — point cloud video, float32, normalised

        Returns
        -------
        logits : (B, num_classes)
        """
        B, T, N, _ = pcv.shape
        assert T == self.T and N == self.N, f"Expected T={self.T}, N={self.N}; got T={T}, N={N}"

        # ── 1. Per-frame PointNet++ encoding ─────────────────────────────────
        # Process all T frames in one batched forward pass
        pcv_flat = pcv.view(B * T, N, 3)  # (B*T, N, 3)

        # SA1 has in_channel=0: it uses only relative XYZ offsets (3 channels).
        # Pass an empty feature tensor so concat produces (3+0)=3 channels.
        feat0 = pcv_flat.new_zeros(B * T, N, 0)  # (B*T, N, 0)
        xyz1, feat1 = self.sa1(pcv_flat, feat0)  # (B*T, N//2, 64)
        xyz2, feat2 = self.sa2(xyz1, feat1)  # (B*T, N//4, d_model)

        # Concatenate absolute XYZ with learned features
        tokens_flat = torch.cat([xyz2, feat2], dim=-1)  # (B*T, N_tok, d_model+3)
        tokens_flat = self.token_proj(tokens_flat)  # (B*T, N_tok, d_model)

        # ── 2. Reshape to (B, T*N_tok, d_model) ─────────────────────────────
        tokens = tokens_flat.view(B, T * self.N_tok, self.d_model)

        # ── 3. STSS: semantic reordering ────────────────────────────────────
        tokens = self.stss(tokens)

        # ── 4. Mamba SSM encoder ─────────────────────────────────────────────
        tokens = self.mamba_enc(tokens)

        # ── 5. STSA: spatio-temporal structure compensation ──────────────────
        tokens = self.stsa(tokens)

        # ── 6. TIS: temporal interaction ────────────────────────────────────
        tokens = self.tis(tokens, T, self.N_tok)

        # ── 7. Global average pooling → classification head ──────────────────
        global_feat = tokens.mean(dim=1)  # (B, d_model)
        logits = self.head(global_feat)  # (B, num_classes)
        return logits


# ─────────────────────────────────────────────────────────────────────────────
# Convenience constructor
# ─────────────────────────────────────────────────────────────────────────────


def build_model(cfg: dict) -> USTSSM:
    """
    Build USTSSM from a config dict (e.g. loaded from YAML).

    Expected keys (all optional, fall back to Xavier-safe defaults):
      num_classes, T, N, d_model, n_layers, d_state
    """
    return USTSSM(
        num_classes=cfg["num_classes"],
        T=cfg.get("T", 8),
        N=cfg.get("N", 512),
        d_model=cfg.get("d_model", 128),
        n_layers=cfg.get("n_layers", 4),
        d_state=cfg.get("d_state", 16),
        sa_radii=cfg.get("sa_radii", [0.1, 0.2]),
        sa_n_samples=cfg.get("sa_n_samples", [16, 16]),
    )
