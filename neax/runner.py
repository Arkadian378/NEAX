"""Execute one (benchmark, method, seed) run and return the result dictionary.

Result schema (``schema = 2``), all numbers JSON-serialisable::

    benchmark, method, seed, fingerprint, schema
    config            NEAXConfig as a dict
    protocol          what the run did (epochs, batch size, schedule, matched quantities, data tag, ...)
    R                 accuracy matrix, R[i][j] = accuracy on experience j after experience i
    metrics           average_accuracy, final_accuracy, forgetting, bwt, (class-weighted variants)
    summary           parameters, FLOPs, gradient updates, proposal / acceptance / budget counters
    events            one entry per inserted block (step, parameters, probe numbers, consolidation diagnostics)
    probes            one entry per kappa measurement (kappa, standard error, parts, decision)
    log               one entry per detector checkpoint
    experiences       parameters / FLOPs at the end of every experience
"""
from __future__ import annotations

import platform
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from . import methods as M
from . import schedules
from .baselines import AdaptedGrowthTrainer, DENInspiredModel, DERInspiredModel, DERTrainer
from .config import NEAXConfig
from .data import DataBundle, eval_accuracy, make_loader, sample_xy, with_stream_ids
from .metrics import compute_cl_metrics, params_stepweighted_mean
from .model import build_model
from .native import run_native
from .trainer import NEAXTrainer
from .utils import count_flops, count_params, get_device, set_seed


def online_steps(bench, data: DataBundle) -> int:
    return schedules.total_online_steps([len(d) for d in data.train_sets], bench.batch_size,
                                        [bench.epochs] * len(data.train_sets))


def build_learner(method: str, cfg: NEAXConfig, data: DataBundle):
    spec = M.get(method)
    if spec.family == "internal":
        model = build_model(cfg, data.input_shape, data.n_classes)
        return NEAXTrainer(model, cfg, data.input_shape)
    if spec.family == "der":
        model = build_model(cfg, data.input_shape, data.n_classes)
        return DERTrainer(model, cfg, data.input_shape)
    if spec.family == "adapter":
        cls = DENInspiredModel if method == "den_style" else DERInspiredModel
        return AdaptedGrowthTrainer(cls(data.input_shape, data.n_classes, cfg), cfg, data.input_shape, method)
    raise ValueError(f"method {method!r} (family {spec.family}) has no online learner")


def run_one(bench, method: str, seed: int, cfg: NEAXConfig, data: DataBundle,
            schedule_steps: Sequence[int] = (), num_workers: int = 0, verbose: bool = True) -> Dict:
    """Train ``method`` on the stream of ``data`` and evaluate after every experience."""
    device = get_device(cfg.device)
    spec = M.get(method)
    T = len(data.train_sets)
    class_counts = [len(c) for c in data.classes]
    versions = {"torch": torch.__version__, "avalanche": data.version, "python": platform.python_version()}

    if spec.family == "native":
        set_seed(seed, cfg.deterministic)
        nat = run_native(method, cfg, bench, data, device, num_workers)
        R, summary, experiences, events, probes, log = nat["R"], nat["summary"], nat["experiences"], [], [], []
        seconds = nat["wall_seconds"]
    else:
        set_seed(seed, cfg.deterministic)
        if spec.schedule != "none":
            cfg = cfg.with_(trigger="schedule", schedule_steps=tuple(int(s) for s in schedule_steps))
        learner = build_learner(method, cfg, data)
        use_ids = bool(getattr(cfg, "probe_dedup_by_id", False)) and getattr(learner, "accepts_ids", False)
        train_sets = with_stream_ids(data.train_sets) if use_ids else data.train_sets
        R = np.zeros((T, len(data.test_sets)))
        experiences: List[Dict] = []
        t0 = time.perf_counter()
        for i, ds in enumerate(data.train_sets):
            for ep in range(bench.epochs):
                loader = make_loader(train_sets[i], bench.batch_size, True, seed * 100000 + i * 1000 + ep, num_workers,
                                     pin=(device.type == "cuda"))
                for batch in loader:
                    x, y = sample_xy(batch)
                    if use_ids:
                        learner.step(x, y.long(), ids=batch[2])
                    else:
                        learner.step(x, y.long())
            train_acc = eval_accuracy(learner.model, ds, device) if learner.needs_train_accuracy else None
            R[i] = [eval_accuracy(learner.model, te, device) for te in data.test_sets]
            experiences.append({"experience": i, "step": learner.t,
                                "parameters": count_params(learner.model),
                                "inference_flops_per_sample": count_flops(learner.model, data.input_shape, device)})
            if verbose:
                print(f"  [{bench.key} {method} s={seed}] exp {i + 1}/{T} seen-mean={R[i, :i + 1].mean():.4f} "
                      f"params={experiences[-1]['parameters']:,} growth={len(learner.events)}", flush=True)
            learner.end_experience(i, T, train_acc)       # growth AFTER measuring the experience just learned
        seconds = time.perf_counter() - t0
        summary = learner.summary()
        summary["params_stepweighted_mean"] = params_stepweighted_mean(summary["params_initial"], learner.events,
                                                                       learner.t)
        summary["params_experience_mean"] = float(np.mean([e["parameters"] for e in experiences]))
        summary["inference_flops_experience_mean"] = float(np.mean([e["inference_flops_per_sample"] for e in experiences]))
        events, probes, log = learner.events, learner.probe_records, learner.log

    return {
        "schema": 2, "benchmark": bench.key, "method": method, "seed": int(seed),
        "config": cfg.to_dict(),
        "protocol": {"epochs": bench.epochs, "batch_size": bench.batch_size, "n_experiences": T,
                     "classes_by_experience": data.classes, "scenario": bench.scenario, "stream": bench.stream,
                     "data_tag": data.tag, "schedule_steps": list(schedule_steps),
                     "online_steps_expected": online_steps(bench, data),
                     "baseline_note": spec.doc},
        "R": R.tolist(), "metrics": compute_cl_metrics(R, class_counts), "summary": summary,
        "events": events, "probes": probes, "log": log, "experiences": experiences,
        "wall_seconds": seconds, "versions": versions,
    }
