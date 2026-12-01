"""Detector signals (Stage I): epistemic uncertainty (BALD, MC-dropout) and CKA representation drift.

Both signals are *proposal* signals. They say that something changed, not that capacity is lacking;
that question is answered by the counterfactual verifier (:mod:`neax.verifier`).
"""
from __future__ import annotations

import contextlib
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import batched_apply, eval_mode


# ------------------------------------------------------------------ uncertainty (BALD)
@contextlib.contextmanager
def mc_dropout_mode(model: nn.Module):
    """eval() everywhere (BatchNorm statistics fixed) but ``nn.Dropout`` layers stay stochastic."""
    states = [(m, m.training) for m in model.modules()]
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.training = True
    try:
        yield model
    finally:
        for m, s in states:
            m.training = s


def entropy(p: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    return -(p * (p + eps).log()).sum(dim=dim)


@torch.no_grad()
def mc_probs(model, x: torch.Tensor, n_samples: int) -> torch.Tensor:
    """(S, B, C) class probabilities from S dropout masks; the deterministic backbone runs once."""
    with mc_dropout_mode(model):
        h0 = model.backbone_features(x)
        return torch.stack([F.softmax(model.tail(h0), dim=-1) for _ in range(n_samples)], dim=0)


def bald_from_probs(probs: torch.Tensor) -> torch.Tensor:
    """BALD = H[mean_s p_s] - mean_s H[p_s] (mutual information), shape (B,)."""
    return (entropy(probs.mean(dim=0)) - entropy(probs).mean(dim=0)).clamp_min(0.0)


@torch.no_grad()
def uncertainty_mean(model, x: torch.Tensor, n_samples: int, signal: str = "bald") -> float:
    """Mean BALD (``signal='bald'``) or predictive entropy (``'entropy'``) over a minibatch (paper Eq. 4)."""
    probs = mc_probs(model, x, n_samples)
    values = bald_from_probs(probs) if signal == "bald" else entropy(probs.mean(dim=0))
    return float(values.mean())


# ----------------------------------------------------------------------- drift (CKA)
def linear_cka(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> float:
    """Linear CKA between feature matrices (n, d1), (n, d2) of the same n samples."""
    x = x.detach().double().flatten(1)
    y = y.detach().double().flatten(1)
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    hsic = (x.T @ y).pow(2).sum()
    nx = (x.T @ x).norm()
    ny = (y.T @ y).norm()
    if nx < eps and ny < eps:          # both degenerate (constant) representations are identical
        return 1.0
    return float((hsic / (nx * ny + eps)).clamp(0.0, 1.0))


@torch.no_grad()
def embed_batched(model, x: torch.Tensor, bs: int = 256) -> torch.Tensor:
    with eval_mode(model):
        return batched_apply(model.embed, x, bs)


@torch.no_grad()
def global_drift(model, anchor, probe_x: torch.Tensor, bs: int = 256) -> float:
    """d_t = 1 - CKA(H_theta_t(R), H_theta_anchor(R)) on the fixed reservoir sample R (paper Eq. 6)."""
    return 1.0 - linear_cka(embed_batched(model, probe_x, bs), embed_batched(anchor, probe_x, bs))
