"""Residual expansion block (Stage III/IV of the paper, Eq. 13-14).

    r(h)  = W2 Drop( GELU( W1 LN(h) + b1 ) ) + b2
    h+    = h + g * r(h)

The block lives in the "tail" between the backbone and the classifier and keeps the feature
dimension d, so appending it never changes the classifier's input size.

Variants (``block_variant``)
----------------------------
``zero_out``   (NEAX)  W2 = 0, b2 = 0 at insertion; g = 1 is a fixed constant (a buffer, so it is
                       *not* counted as a parameter). Exact identity at insertion, yet W2 receives a
                       non-zero gradient at the very first step.
``zero_gate``          standard initialisation of W1, W2; the scalar gate g is a trainable parameter
                       initialised at 0 (identity at insertion, but the gradient of everything inside the
                       block is multiplied by g = 0 at the first step).
``ungated``            standard initialisation and g = 1: NOT function preserving (ablation only).
``identity``           no parameters: used for "extra-compute" controls (same consolidation, no new block).

The first preprint counted the fixed gate of ``zero_out`` as a parameter (1,225 instead of 1,224
parameters per block at d = 64, m = 8); here a fixed constant is a buffer.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class IdentityBlock(nn.Module):
    """No parameters, forward = identity (head-only / extra-compute control)."""

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h


class ResidualBlock(nn.Module):
    def __init__(self, d: int, width: int, dropout: float = 0.1, trainable_gate: bool = False,
                 zero_output: bool = False):
        super().__init__()
        self.d, self.width = d, width
        self.ln = nn.LayerNorm(d)
        self.mlp_in = nn.Linear(d, width)
        self.mlp_out = nn.Linear(width, d)
        self.drop = nn.Dropout(dropout)
        if trainable_gate:
            self.gate = nn.Parameter(torch.zeros(()))            # zero_gate: g_0 = 0, learned
        else:
            self.register_buffer("gate", torch.ones(()))         # fixed g = 1, not a parameter
        if zero_output:
            nn.init.zeros_(self.mlp_out.weight)
            nn.init.zeros_(self.mlp_out.bias)

    def residual(self, h: torch.Tensor) -> torch.Tensor:
        return self.mlp_out(self.drop(F.gelu(self.mlp_in(self.ln(h)))))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.gate * self.residual(h)


def make_block(variant: str, d: int, width: int, dropout: float = 0.1) -> nn.Module:
    if variant == "identity":
        return IdentityBlock()
    if variant == "zero_out":
        return ResidualBlock(d, width, dropout, trainable_gate=False, zero_output=True)
    if variant == "zero_gate":
        return ResidualBlock(d, width, dropout, trainable_gate=True, zero_output=False)
    if variant == "ungated":
        return ResidualBlock(d, width, dropout, trainable_gate=False, zero_output=False)
    raise ValueError(f"unknown block variant {variant!r}")


def estimate_block_cost(variant: str, d: int, width: int):
    """(parameters, inference FLOPs per sample) of one block, from closed forms (no allocation)."""
    from . import arch
    return arch.block_params(d, width, variant), arch.block_flops(d, width, variant)
