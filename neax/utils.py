"""Shared PyTorch utilities: seeding, RNG isolation, evaluation helpers, FLOP counting."""
from __future__ import annotations

import contextlib
import os
import random
from typing import Callable, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- reproducibility
def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and Torch; optionally request deterministic kernels.

    ``deterministic=True`` makes repeated runs with the same seed agree up to operations that PyTorch
    cannot make deterministic on GPU (those only emit a warning instead of failing). The first
    preprint did not request deterministic kernels, so two runs of the same seed could differ.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


@contextlib.contextmanager
def isolated_rng_state():
    """Run temporary stochastic work without advancing the caller's RNG streams.

    Python, NumPy, Torch CPU and every CUDA generator are saved and restored. Used for everything
    that only *observes* the model (MC-dropout monitoring, counterfactual probes), so that measuring
    cannot change the online trajectory: with this guard a rejected proposal leaves the run
    bit-identical to the run that never made the proposal.
    """
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


# ------------------------------------------------------------------------------ modules
def count_params(module: nn.Module) -> int:
    """All parameters, trainable or not. (Fixed scalars are buffers, so they are not counted.)"""
    return sum(p.numel() for p in module.parameters())


def freeze(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad_(False)


@contextlib.contextmanager
def eval_mode(model: nn.Module):
    """``model.eval()`` that restores the previous ``training`` flag of every sub-module."""
    states = [(m, m.training) for m in model.modules()]
    model.eval()
    try:
        yield model
    finally:
        for m, s in states:
            m.training = s


def batched_apply(fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, bs: int = 256) -> torch.Tensor:
    if len(x) == 0:
        raise ValueError("batched_apply on an empty tensor")
    return torch.cat([fn(x[i: i + bs]) for i in range(0, len(x), bs)], dim=0)


# -------------------------------------------------------------------------------- evaluation
@torch.no_grad()
def per_sample_ce(model: nn.Module, x: torch.Tensor, y: torch.Tensor, bs: int = 256) -> torch.Tensor:
    """Cross-entropy of every sample (eval mode), shape (n,)."""
    out = []
    with eval_mode(model):
        for i in range(0, len(x), bs):
            out.append(F.cross_entropy(model(x[i: i + bs]), y[i: i + bs], reduction="none"))
    return torch.cat(out) if out else x.new_zeros(0)


@torch.no_grad()
def evaluate_memory(model: nn.Module, x: torch.Tensor, y: torch.Tensor, bs: int = 256) -> Tuple[float, float]:
    """(mean CE, accuracy) on ``(x, y)`` in eval mode; NaNs for an empty set."""
    if len(x) == 0:
        return float("nan"), float("nan")
    loss, correct = 0.0, 0
    with eval_mode(model):
        for i in range(0, len(x), bs):
            logits = model(x[i: i + bs])
            yy = y[i: i + bs]
            loss += float(F.cross_entropy(logits, yy, reduction="sum"))
            correct += int((logits.argmax(-1) == yy).sum())
    return loss / len(x), correct / len(x)


# ---------------------------------------------------------------------------------- FLOPs
@torch.no_grad()
def count_flops(model: nn.Module, input_shape: Sequence[int], device=None) -> float:
    """Inference FLOPs per sample (2 x MACs) of every Conv2d and Linear layer, via forward hooks."""
    total = [0.0]
    hooks = []

    def conv_hook(m, inp, out):
        kh, kw = m.kernel_size
        total[0] += 2.0 * (m.in_channels // m.groups) * kh * kw * out[0].numel()

    def lin_hook(m, inp, out):
        total[0] += 2.0 * m.in_features * m.out_features

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin_hook))
    device = device if device is not None else next(model.parameters()).device
    x = torch.zeros(1, *input_shape, device=device)
    try:
        with eval_mode(model):
            model(x)
    finally:
        for h in hooks:
            h.remove()
    return float(total[0])
