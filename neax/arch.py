"""Analytic architecture bookkeeping (no PyTorch needed).

This module knows how many parameters the compact backbones have *without building them*.
It is used for two things:

* choosing the width of a *static* network whose size matches the final size of NEAX
  (the control requested by the reviewers: "a static net as large as NEAX at the end");
* sanity checks: the closed forms below reproduce the sizes quoted in the paper
  (34,356 / 122,884 for the CIFAR-100 CNN at width 0.5 / 1.0, 31,106 / 116,434 for CORe50,
  12,786 / 52,650 for the Permuted-MNIST MLP, 10,444 for the 0.25-width CNN).
  ``tests/test_arch.py`` asserts this, and ``tests/test_torch_models.py`` checks the closed
  forms against real ``nn.Module`` parameter counts.

Notation
--------
CNN backbone (three conv-BN-ReLU-pool stages, global average pooling, one linear "feature" layer):
    c = channels of the first stage (the next stages use 2c and 4c), f = feature dimension.
MLP backbone: h = hidden units of the first layer, f = feature dimension.
Both are followed by a linear classifier with ``n_classes`` outputs.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

# Channel / feature widths of the width-multiplier-1.0 networks.
BASE_CHANNELS = 32      # CNN: first-stage channels at width 1.0
BASE_HIDDEN = 256       # MLP: first-layer units at width 1.0
DEFAULT_FEAT_DIM = 128  # feature dimension at width 1.0


def round_to(v: float, q: int = 4) -> int:
    """Round ``v`` to the nearest multiple of ``q`` (at least ``q``).

    The expression is identical to the one used when the paper's numbers were produced
    (Python's ``round`` is banker's rounding, so we deliberately do not "improve" it).
    """
    return max(q, int(round(v / float(q))) * q)


# ----------------------------------------------------------------------------- dimensions
def cnn_dims(width_mult: float, feat_dim: int = DEFAULT_FEAT_DIM,
             channels: Optional[int] = None, feat: Optional[int] = None) -> Tuple[int, int]:
    """(c, f) of the CNN for a width multiplier, unless explicit overrides are given."""
    c = int(channels) if channels is not None else round_to(BASE_CHANNELS * width_mult)
    f = int(feat) if feat is not None else round_to(feat_dim * width_mult)
    return c, f


def mlp_dims(width_mult: float, feat_dim: int = DEFAULT_FEAT_DIM,
             hidden: Optional[int] = None, feat: Optional[int] = None) -> Tuple[int, int]:
    """(h, f) of the MLP for a width multiplier, unless explicit overrides are given."""
    h = int(hidden) if hidden is not None else round_to(BASE_HIDDEN * width_mult)
    f = int(feat) if feat is not None else round_to(feat_dim * width_mult)
    return h, f


# ------------------------------------------------------------------------ parameter counts
def cnn_params(c: int, f: int, n_classes: int, in_ch: int = 3) -> int:
    """Trainable parameters of backbone + classifier for the CNN.

    conv1 (no bias) 9*in*c, conv2 18c^2, conv3 72c^2; BatchNorm weight+bias: 2c + 4c + 8c;
    feature linear 4c*f + f; classifier f*n + n.
    """
    return 9 * in_ch * c + 14 * c + 90 * c * c + 4 * c * f + f + f * n_classes + n_classes


def mlp_params(h: int, f: int, n_classes: int, in_dim: int) -> int:
    return in_dim * h + h + h * f + f + f * n_classes + n_classes


def block_params(d: int, width: int, variant: str = "zero_out") -> int:
    """Trainable parameters of one residual expansion block.

    LayerNorm (2d) + W1 (d*m + m) + W2 (m*d + d). The scalar gate only counts as a parameter
    in the ``zero_gate`` variant; in the other variants it is a fixed constant (buffer).
    """
    if variant == "identity":
        return 0
    n = 2 * d + d * width + width + width * d + d
    return n + (1 if variant == "zero_gate" else 0)


def block_flops(d: int, width: int, variant: str = "zero_out") -> float:
    """Inference FLOPs per sample of one block (Linear layers only, 2 FLOPs per MAC)."""
    if variant == "identity":
        return 0.0
    return 2.0 * (d * width + width * d)


def backbone_params(kind: str, n_classes: int, input_shape, c_or_h: int, f: int) -> int:
    if kind == "cnn":
        return cnn_params(c_or_h, f, n_classes, in_ch=int(input_shape[0]))
    if kind == "mlp":
        in_dim = 1
        for s in input_shape:
            in_dim *= int(s)
        return mlp_params(c_or_h, f, n_classes, in_dim)
    raise ValueError(f"unknown backbone {kind!r}")


def initial_params(kind: str, n_classes: int, input_shape, width_mult: float,
                   feat_dim: int = DEFAULT_FEAT_DIM) -> int:
    """Parameter count of the network built with ``backbone_width_mult=width_mult``."""
    dims = cnn_dims(width_mult, feat_dim) if kind == "cnn" else mlp_dims(width_mult, feat_dim)
    return backbone_params(kind, n_classes, input_shape, dims[0], dims[1])


# ------------------------------------------------------------- static networks of a target size
STATIC_SHAPES = ("uniform", "channels", "feat")


def _best_feat(count, c: int, target: int, f_min: int = 1, f_max: int = 8192) -> int:
    """Feature size f in [f_min, f_max] whose parameter count is closest to ``target`` (c fixed).

    The count is strictly increasing in f, so a binary search finds the crossing point.
    """
    lo, hi = f_min, f_max
    while lo < hi:
        mid = (lo + hi) // 2
        if count(c, mid) < target:
            lo = mid + 1
        else:
            hi = mid
    cands = [f for f in (lo - 1, lo) if f_min <= f <= f_max]
    return min(cands, key=lambda f: (abs(count(c, f) - target), f))


def match_static(kind: str, target: int, n_classes: int, input_shape, width_mult: float,
                 feat_dim: int = DEFAULT_FEAT_DIM, shape: str = "uniform") -> Dict[str, int]:
    """Dimensions of a *static* network with (almost exactly) ``target`` parameters.

    Integer channel counts make the parameter count a coarse function of the stage width (about
    3.6k parameters per channel for the CIFAR CNN), so every shape ends by fine-tuning the
    feature size, which moves the count by only ~130 parameters per unit. Three complementary
    ways of spending the extra budget are offered so that the "static baseline" does not depend
    on one arbitrary architectural choice; the suite runs all of them.

    ``uniform``   stage width and feature size scaled by one common factor (the ratio of the
                  width-``width_mult`` network is kept up to integer rounding);
    ``channels``  widest stages that fit with the base feature size, remainder spent on features
                  (so the stages are at least as wide as in ``uniform``);
    ``feat``      stages of the base network, only the feature layer is widened.

    Returns ``{"channels": c, "feat": f, "params": P}`` (``channels`` is the MLP hidden size for
    ``kind == "mlp"``), where ``P`` is the exact analytic count: within ~0.5% of ``target``.
    """
    if shape not in STATIC_SHAPES:
        raise ValueError(f"shape must be one of {STATIC_SHAPES}")
    dims = cnn_dims if kind == "cnn" else mlp_dims
    c0, f0 = dims(width_mult, feat_dim)

    def count(c: int, f: int) -> int:
        return backbone_params(kind, n_classes, input_shape, c, f)

    if shape in ("feat", "channels") and target < count(c0, f0):
        raise ValueError(f"target {target} is below the starting network ({count(c0, f0)} parameters); "
                         f"shape {shape!r} can only widen it")
    if shape == "feat":
        c, f = c0, _best_feat(count, c0, target)
    elif shape == "channels":
        c = c0
        while count(c + 1, f0) <= target:
            c += 1
        c, f = c, _best_feat(count, c, target, f_min=f0)
    else:  # uniform
        best = None
        for k in range(1, 8001):
            s = k / 1000.0
            cc, ff = max(1, int(round(c0 * s))), max(1, int(round(f0 * s)))
            err = abs(count(cc, ff) - target)
            if best is None or err < best[0]:
                best = (err, cc)
        c = best[1]
        f = _best_feat(count, c, target)
        # When one extra unit of width already overshoots the target (the MLP: ~800 parameters per hidden
        # unit), the feature layer would be squeezed to a few units to compensate (e.g. 17 hidden / 4 features
        # instead of 16 / 8). Step back to the previous width until the feature size is at least 75 % of its
        # proportional value; every case where it already is (all the CNN benchmarks) is left unchanged.
        while c > c0 and f < 0.75 * f0 * c / c0:
            c -= 1
            f = _best_feat(count, c, target)
    return {"channels": c, "feat": f, "params": count(c, f)}
