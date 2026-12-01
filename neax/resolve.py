"""Turn (benchmark, method, seed) into a concrete :class:`NEAXConfig` (torch-free).

Precedence, lowest to highest::

    NEAXConfig defaults
    < benchmark (backbone, width, memory, budget, benchmark-specific overrides)
    < config file "all"  <  config file "benchmarks"[benchmark]
    < method recipe (neax/methods.py)  <  config file "methods"[spec.follows]  <  config file "methods"[method]
      (e.g. tuned lambda_replay; ``follows`` lets a variant inherit the tuned section of the method it varies)
    < values derived from the NEAX run of the same seed (static sizes, counts, rates)
    < command line --set

so a tuned value can refine a method but never silently overrides what defines the method (the
recipe), and a command-line override beats everything.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, Optional, Tuple

from . import methods as M
from . import schedules
from .config import FIELDS_ADDED_AFTER_2_0, NEAXConfig
from .protocol import CODE_VERSION, Benchmark, fingerprint


def resolve_config(bench: Benchmark, method: str, seed: int, file_cfg: Optional[Dict] = None,
                   cli_set: Optional[Dict[str, Any]] = None, device: str = "cpu",
                   anchor_summary: Optional[Dict] = None) -> Tuple[NEAXConfig, Optional[int]]:
    """Returns ``(config, schedule_count)``; ``schedule_count`` is None for non-scheduled methods."""
    file_cfg = file_cfg or {"all": {}, "benchmarks": {}, "methods": {}}
    spec = M.get(method)

    kw: Dict[str, Any] = dict(
        backbone=bench.backbone, feat_dim=bench.feat_dim,
        backbone_width_mult=bench.large_width if spec.large else bench.width,
        memory_size=bench.memory_size, max_params=bench.budget(), batch_size_unused=None,
    )
    kw.pop("batch_size_unused")
    kw.update(dict(bench.cfg_overrides))
    kw.update(file_cfg.get("all", {}))
    kw.update(file_cfg.get("benchmarks", {}).get(bench.key, {}))
    kw.update(spec.overrides)
    if spec.follows:                                  # e.g. kz_static_final_* take the tuned Replay weight
        kw.update(file_cfg.get("methods", {}).get(spec.follows, {}))
    kw.update(file_cfg.get("methods", {}).get(method, {}))

    derived = M.derive_overrides(spec, bench.backbone, bench.n_classes, bench.input_shape, bench.width,
                                 bench.feat_dim, anchor_summary)
    count = derived.pop("_schedule_count", None)
    kw.update(derived)
    kw.update(cli_set or {})
    kw.update(seed=int(seed), device=device)

    schedule_count: Optional[int] = None
    if spec.schedule == "even_fixed":
        schedule_count = spec.schedule_count
    elif spec.schedule in ("even_matched", "random_matched"):
        schedule_count = int(count)
    cfg = replace(NEAXConfig(), **kw)
    return cfg.validate(), schedule_count


def schedule_steps(method: str, cfg: NEAXConfig, schedule_count: Optional[int], n_steps: int, seed: int):
    """Pre-computed growth steps of a scheduled method ([] for everything else)."""
    spec = M.get(method)
    if spec.schedule == "none" or not schedule_count:
        return []
    if spec.schedule == "random_matched":
        return schedules.random_steps(n_steps, schedule_count, cfg.warmup_steps, cfg.checkpoint_every, seed)
    return schedules.evenly_spaced(n_steps, schedule_count, cfg.warmup_steps, cfg.checkpoint_every)


def run_fingerprint(bench: Benchmark, method: str, seed: int, cfg: NEAXConfig, steps, dev_fraction,
                    anchor_fp: Optional[str], extra: Optional[Dict] = None) -> str:
    """Hash of everything that determines a result (the device is deliberately excluded)."""
    c = cfg.to_dict()
    c.pop("device", None)
    defaults = NEAXConfig().to_dict()
    for k in FIELDS_ADDED_AFTER_2_0:                 # new options at their default do not change old fingerprints
        if c.get(k) == defaults[k]:
            c.pop(k, None)
    payload = {"code": CODE_VERSION, "benchmark": bench.key, "bench_def": bench.__dict__ | {"cfg_overrides": list(bench.cfg_overrides)},
               "method": method, "seed": seed, "config": c, "steps": list(steps),
               "dev_fraction": dev_fraction, "anchor": anchor_fp, "extra": extra or {}}
    return fingerprint(payload)
