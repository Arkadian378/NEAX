"""Compact backbones and the growable network ``backbone -> [block]* -> dropout -> classifier``.

The classifier has the full output dimensionality from initialisation (class-incremental streams
therefore never change the head; unseen-class logits are simply pushed down by the CE loss).
All sizes come from :mod:`neax.arch`, so the analytic parameter counts used to size static baselines
are exactly the sizes of the networks built here (``tests/test_torch_models.py`` checks it).
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from . import arch


class MLPBackbone(nn.Module):
    """Flatten -> Linear(in, hidden) -> ReLU -> Linear(hidden, feat) -> ReLU."""

    def __init__(self, in_dim: int, hidden: int, feat: int):
        super().__init__()
        self.feat_dim = feat
        self.stage1 = nn.Sequential(nn.Flatten(), nn.Linear(in_dim, hidden), nn.ReLU())
        self.stage2 = nn.Sequential(nn.Linear(hidden, feat), nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stage2(self.stage1(x))

    def stages(self) -> List[nn.Module]:
        return [self.stage1, self.stage2]


def _conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class CNNBackbone(nn.Module):
    """Three conv-BN-ReLU-pool stages (c, 2c, 4c channels), global average pooling, Linear -> ReLU."""

    def __init__(self, in_ch: int, channels: int, feat: int):
        super().__init__()
        self.feat_dim = feat
        self.s1 = _conv_block(in_ch, channels)
        self.s2 = _conv_block(channels, 2 * channels)
        self.s3 = _conv_block(2 * channels, 4 * channels)
        self.s4 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4 * channels, feat), nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.s4(self.s3(self.s2(self.s1(x))))

    def stages(self) -> List[nn.Module]:
        return [self.s1, self.s2, self.s3, self.s4]


def build_backbone(kind: str, input_shape: Sequence[int], feat_dim: int, width_mult: float,
                   channels: Optional[int] = None, feat: Optional[int] = None) -> nn.Module:
    if kind == "cnn":
        c, f = arch.cnn_dims(width_mult, feat_dim, channels, feat)
        return CNNBackbone(int(input_shape[0]), c, f)
    if kind == "mlp":
        h, f = arch.mlp_dims(width_mult, feat_dim, channels, feat)
        return MLPBackbone(int(math.prod(input_shape)), h, f)
    raise ValueError(f"unknown backbone {kind!r}")


class NEAXModel(nn.Module):
    """backbone -> sequential residual blocks -> dropout -> linear classifier.

    Dropout lives only in the tail (blocks + pre-classifier dropout), the backbone is deterministic
    once BatchNorm is in eval mode: MC-dropout therefore computes the backbone features once and
    repeats only the tail S times.
    """

    def __init__(self, backbone: nn.Module, num_classes: int, dropout: float = 0.2):
        super().__init__()
        self.backbone = backbone
        self.feat_dim = backbone.feat_dim
        self.blocks = nn.ModuleList()
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.feat_dim, num_classes)

    def backbone_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def tail(self, h0: torch.Tensor) -> torch.Tensor:
        h = h0
        for b in self.blocks:
            h = b(h)
        return self.head(self.drop(h))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Features after the backbone and all blocks (the representation compared by CKA)."""
        h = self.backbone(x)
        for b in self.blocks:
            h = b(h)
        return h

    def forward_with_embed(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.embed(x)
        return self.head(self.drop(h)), h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_embed(x)[0]

    def add_block(self, block: nn.Module) -> None:
        self.blocks.append(block.to(self.head.weight.device))


def build_model(cfg, input_shape: Sequence[int], num_classes: int) -> NEAXModel:
    backbone = build_backbone(cfg.backbone, input_shape, cfg.feat_dim, cfg.backbone_width_mult,
                              cfg.channels, cfg.feat)
    return NEAXModel(backbone, num_classes=num_classes, dropout=cfg.dropout)
