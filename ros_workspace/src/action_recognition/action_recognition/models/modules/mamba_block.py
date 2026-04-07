"""
models/modules/mamba_block.py
==============================
Thin wrapper around mamba_ssm.Mamba that gracefully degrades to a
GRU-based fallback when mamba_ssm is not available (e.g. unit tests
without a GPU).

Xavier notes
------------
* triton is stripped from mamba-ssm at build time (see Dockerfile).
* Use d_state ≤ 16 and d_conv = 4 to stay within 8 GB unified memory.
* bfloat16 is NOT available on Xavier (Volta) — keep float32.
"""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor

try:
    from mamba_ssm import Mamba as _Mamba  # type: ignore

    _MAMBA_AVAILABLE = True
except ImportError:
    _MAMBA_AVAILABLE = False


class MambaBlock(nn.Module):
    """
    One Mamba layer with pre-norm and residual connection.

    Parameters
    ----------
    d_model  : int — token embedding dimension
    d_state  : int — SSM state size (keep ≤ 16 for Xavier)
    d_conv   : int — local convolution width inside Mamba
    expand   : int — inner MLP expansion factor (keep ≤ 2 for Xavier)
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)

        if _MAMBA_AVAILABLE:
            self.mamba = _Mamba(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
        else:
            # CPU / test fallback — GRU with matching hidden size
            self.mamba = _GRUFallback(d_model)

    def forward(self, x: Tensor) -> Tensor:
        """
        Parameters
        ----------
        x : (B, L, d_model)   — sequence of tokens

        Returns
        -------
        (B, L, d_model)
        """
        return x + self.mamba(self.norm(x))


class _GRUFallback(nn.Module):
    """GRU substitute when mamba_ssm is unavailable."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.gru = nn.GRU(d_model, d_model, batch_first=True)

    def forward(self, x: Tensor) -> Tensor:
        out, _ = self.gru(x)
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Stack of Mamba blocks
# ─────────────────────────────────────────────────────────────────────────────


class MambaEncoder(nn.Module):
    """
    Stack of N MambaBlocks with a final LayerNorm.

    Parameters
    ----------
    d_model    : int
    num_layers : int — depth of stack (4 is a good Xavier default)
    d_state    : int
    d_conv     : int
    expand     : int
    """

    def __init__(
        self,
        d_model: int,
        num_layers: int = 4,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList([MambaBlock(d_model, d_state, d_conv, expand) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor) -> Tensor:
        """
        Parameters
        ----------
        x : (B, L, d_model)

        Returns
        -------
        (B, L, d_model)
        """
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)
