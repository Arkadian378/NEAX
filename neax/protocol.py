"""Benchmarks and experiments of the suite (torch-free).

A *benchmark* fixes everything that is common to all methods compared on it: dataset and stream,
backbone width, epochs, batch size, replay buffer, hard parameter budget. A *method* (see
:mod:`neax.methods`) only changes what the method itself changes. An *experiment* is a list of
(benchmark, method) pairs run on a list of seeds; it corresponds to a question raised in review.

Result files live at ``<results>/<benchmark>/<method>_seed<k>.json`` and carry a fingerprint of the
exact configuration, so a method that appears in several experiments (typically ``neax`` and
``replay``) is computed once and reused, while a changed hyper-parameter forces a recomputation.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import arch

BATCH_SIZE = 64          # online minibatch size, all methods
CODE_VERSION = "2.0"     # bump when a change of the code may change results (2.1 changes are opt-in, see FIXES.md G)


@dataclass(frozen=True)
class Benchmark:
    key: str
    label: str
    dataset: str                      # cifar100 | cifar10 | core50 | permuted_mnist | synthetic
    backbone: str                     # cnn | mlp
    width: float                      # width multiplier of the initial network
    epochs: int                       # epochs per experience (online passes over each experience)
    n_classes: int
    input_shape: Tuple[int, ...]
    n_experiences: Optional[int]      # None: fixed by the dataset (CORe50 NC has 9)
    max_params: Optional[int]         # hard budget P_max (None: derived as 3 * P0)
    stream: str = "regular"           # regular | irregular
    classes_per_experience: Optional[Tuple[int, ...]] = None
    memory_size: int = 1000
    large_width: float = 1.0          # "static large" reference
    feat_dim: int = 128
    scenario: str = "class-IL"        # class-IL | domain-IL
    batch_size: int = BATCH_SIZE
    cfg_overrides: Tuple[Tuple[str, Any], ...] = ()     # benchmark-specific config (smoke test only)

    # ---- derived quantities (pure arithmetic, see neax/arch.py)
    def initial_params(self, width: Optional[float] = None) -> int:
        w = self.width if width is None else width
        return arch.initial_params(self.backbone, self.n_classes, self.input_shape, w, self.feat_dim)

    def budget(self) -> int:
        return int(self.max_params) if self.max_params is not None else 3 * self.initial_params()

    def large_params(self) -> int:
        return self.initial_params(self.large_width)


def _cifar(key, label, width, budget, **kw) -> Benchmark:
    return Benchmark(key, label, "cifar100", "cnn", width, 5, 100, (3, 32, 32), 10, budget, **kw)


_BENCH: List[Benchmark] = [
    # ---- the five benchmarks of the paper
    _cifar("cifar100_w050", "Split CIFAR-100, w=0.5", 0.5, 80_000),
    _cifar("cifar100_irregular_w050", "CIFAR-100 irregular 5/15, w=0.5", 0.5, 80_000, stream="irregular",
           classes_per_experience=(5, 15, 5, 15, 5, 15, 5, 15, 5, 15)),
    Benchmark("core50_w050", "CORe50 NC", "core50", "cnn", 0.5, 1, 50, (3, 128, 128), None, 80_000),
    Benchmark("pmnist_mlp", "Permuted MNIST", "permuted_mnist", "mlp", 0.0625, 1, 10, (1, 28, 28), 10, 45_000,
              scenario="domain-IL"),
    _cifar("cifar100_w025", "Split CIFAR-100, w=0.25", 0.25, 30_000),
    # ---- additions for the review (higher-accuracy regimes)
    Benchmark("cifar10_w050", "Split CIFAR-10 (5 exp.), w=0.5", "cifar10", "cnn", 0.5, 5, 10, (3, 32, 32), 5, None),
    _cifar("cifar100_w050_m5000", "Split CIFAR-100, w=0.5, M=5000", 0.5, 80_000, memory_size=5000),
    _cifar("cifar100_w100", "Split CIFAR-100, w=1.0", 1.0, None),
    # ---- width study (hard budget 3 * P0)
    *[_cifar(f"cifar100_sweep_w{int(round(w * 100)):03d}", f"Split CIFAR-100, w={w}", w, None)
      for w in (0.25, 0.5, 0.75, 1.0, 1.25)],
    # ---- wiring check only (random data; never report as evidence)
    Benchmark("synthetic", "Synthetic smoke test", "synthetic", "cnn", 0.25, 2, 6, (3, 32, 32), 3, 30_000,
              batch_size=8, memory_size=200,
              cfg_overrides=(("warmup_steps", 2), ("checkpoint_every", 2), ("mc_samples", 2), ("u_every", 1),
                             ("norm_warmup", 1), ("tau_high", 0.0), ("tau_low", -0.5), ("q_consecutive", 1),
                             ("cooldown_checkpoints", 2), ("probe_steps", 3), ("consolidation_steps", 3),
                             ("adaptation_steps", 2), ("replay_batch", 8), ("recent_batches", 5),
                             ("probe_size", 32), ("n_consolidation_samples", 8))),
]
BENCHMARKS: Dict[str, Benchmark] = {b.key: b for b in _BENCH}

PAPER_BENCHMARKS = ("cifar100_w050", "cifar100_irregular_w050", "core50_w050", "pmnist_mlp", "cifar100_w025")
SWEEP_BENCHMARKS = tuple(b.key for b in _BENCH if b.key.startswith("cifar100_sweep"))


def get_benchmark(key: str) -> Benchmark:
    if key not in BENCHMARKS:
        raise KeyError(f"unknown benchmark {key!r}; known: {sorted(BENCHMARKS)}")
    return BENCHMARKS[key]


def expected_online_steps(b: Benchmark, sizes: Sequence[int]) -> int:
    """Online updates of the whole stream given the training-set size of each experience."""
    return int(sum(math.ceil(n / b.batch_size) * b.epochs for n in sizes))


# ------------------------------------------------------------------------------- experiments
@dataclass(frozen=True)
class Experiment:
    name: str
    question: str                      # the review point it answers
    benchmarks: Tuple[str, ...]
    methods: Tuple[str, ...]


_MAIN_METHODS = ("naive", "replay", "replay_lam1", "static_large", "scheduled3", "scheduled_legacy",
                 "neax", "der", "derpp", "ewc", "lwf", "den_style", "der_expand_style")

EXPERIMENTS: Dict[str, Experiment] = {e.name: e for e in [
    Experiment("smoke", "Wiring check on synthetic data (all code paths, a few seconds each).",
               ("synthetic",),
               ("naive", "replay", "static_large", "static_final_channels", "neax", "neax_detector_only",
                "neax_random_exact", "neax_random_bernoulli", "scheduled3", "scheduled_matched",
                "random_matched", "headonly_matched", "neax_zero_gate", "neax_gradmax", "der", "derpp",
                "den_style", "der_expand_style", "neax_kz", "neax_kz_fixed", "neax_kz_wide",
                "kz_random_exact", "kz_static_final_channels", "kz_static_final_feat",
                "neax_adaptive", "neax_adaptive_z0", "neax_adaptive_iddedup", "adaptive_random_exact",
                "adaptive_random_matched", "adaptive_static_final_channels", "adaptive_static_final_feat")),
    Experiment("main", "Main table: all methods under one common protocol, more seeds, paired statistics.",
               PAPER_BENCHMARKS, _MAIN_METHODS),
    Experiment("e1_static", "(1) Static networks as large as NEAX at the end (three width allocations), "
                            "plus Replay and the 3x static net.",
               PAPER_BENCHMARKS,
               ("replay", "neax", "static_final_uniform", "static_final_channels", "static_final_feat",
                "static_large")),
    Experiment("e2_verifier", "(2) Does the verifier do more than limit the growth frequency? Detector only, "
                              "random acceptance with the same number of expansions, calendar and head-only "
                              "controls, acceptance-threshold sweep.",
               PAPER_BENCHMARKS,
               ("replay", "neax", "neax_detector_only", "neax_random_exact", "neax_random_bernoulli",
                "scheduled_matched", "random_matched", "headonly_matched", "neax_gain0", "neax_gain_pos",
                "neax_no_dedup")),
    Experiment("e3_der", "(3) DER / DER++ configuration: in-house versions on the same reservoir "
                         "(tuned on a development split) next to the Avalanche versions of the preprint.",
               ("cifar100_w050", "cifar100_irregular_w050", "cifar100_w025"),
               ("replay", "replay_lam1", "der", "derpp", "der_native", "derpp_native")),
    Experiment("e4_regimes", "(4) Larger gains / higher absolute accuracy: Split CIFAR-10, a 5x larger buffer, "
                             "and a wider starting network.",
               ("cifar10_w050", "cifar100_w050_m5000", "cifar100_w100"),
               ("replay", "neax", "static_final_channels", "static_large", "scheduled_matched")),
    Experiment("e5_related", "(5) Growth operators and published growth baselines inside the same protocol "
                             "(zero-output vs zero-gate vs GradMax-style init, DEN/DER adaptations, head-only).",
               ("cifar100_w050", "cifar100_w025"),
               ("replay", "neax", "neax_zero_gate", "neax_gradmax", "headonly_matched", "den_style",
                "der_expand_style")),
    Experiment("e6_verifier2", "(6) Evidence-based verifier (kappa - z*SE rule, sequential probe horizon, wide "
                               "validation pools) against the paper's verifier, the positive-threshold variants, "
                               "random acceptance and an equal-size static net, all matched to neax_kz.",
               PAPER_BENCHMARKS,
               ("replay", "neax", "neax_gain_pos", "neax_gain0", "neax_kz", "neax_kz_fixed", "neax_kz_wide",
                "kz_random_exact", "kz_static_final_channels", "kz_static_final_feat",
                "neax_adaptive", "neax_adaptive_z0", "neax_adaptive_iddedup", "adaptive_random_exact",
                "adaptive_random_matched", "adaptive_static_final_channels", "adaptive_static_final_feat")),
    Experiment("e7_adaptive", "(7) Adaptive-horizon (MCTS-inspired) verifier against the paper's verifier, its z = 0 "
                              "and id-dedup ablations, random acceptance with the same number of expansions, random "
                              "timing, and equal-size static nets, all matched to neax_adaptive.",
               PAPER_BENCHMARKS,
               ("replay", "neax", "neax_adaptive", "neax_adaptive_z0", "neax_adaptive_iddedup", "adaptive_random_exact",
                "adaptive_random_matched", "adaptive_static_final_channels", "adaptive_static_final_feat")),
    Experiment("sweep", "Width study: expansions and budget use as a function of the initial width.",
               SWEEP_BENCHMARKS, ("replay", "neax", "static_final_channels")),
]}

# Avalanche-native rows (EWC, LwF, Avalanche DER/DER++) are reference rows: they need the official Avalanche stream
# and, as in the first preprint, are run on Split CIFAR-100 only.
NATIVE_BENCHMARKS = ("cifar100_w050", "cifar100_w025")

DEFAULT_SEEDS = tuple(range(10))
TUNING_SEEDS = (30, 31, 32)             # development seeds, never used for reported results


def get_experiment(name: str) -> Experiment:
    if name not in EXPERIMENTS:
        raise KeyError(f"unknown experiment {name!r}; known: {sorted(EXPERIMENTS)}")
    return EXPERIMENTS[name]


def order_methods(methods: Sequence[str]) -> List[str]:
    """Anchors first ('neax' before any other anchor), then everything else in the given order (no duplicates).

    A requested method that needs the run of another method of the same seed (``MethodSpec.anchor_method``) pulls
    that method in even if it was not requested.
    """
    from .methods import METHODS
    wanted = {m for m in methods if is_anchor_method(m)}
    wanted |= {METHODS[m].anchor_method for m in methods if m in METHODS and METHODS[m].anchor}
    out: List[str] = sorted(wanted, key=lambda a: (a != "neax", a))
    for m in methods:
        if m not in out:
            out.append(m)
    return out


def is_anchor_method(method: str) -> bool:
    """Is ``method`` the anchor of some other method (so it must run first on each seed)?"""
    from .methods import METHODS
    return any(s.anchor and s.anchor_method == method for s in METHODS.values())


def _needs_anchor(method: str) -> bool:
    from .methods import METHODS
    return METHODS[method].anchor if method in METHODS else False


# ------------------------------------------------------------------------------ fingerprints
def fingerprint(payload: dict) -> str:
    """Stable short hash of a JSON-serialisable description of a run."""
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def result_path(root, benchmark: str, method: str, seed: int):
    from pathlib import Path
    return Path(root) / benchmark / f"{method}_seed{seed}.json"
