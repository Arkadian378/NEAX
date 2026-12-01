"""Avalanche-native strategies (EWC, LwF, and the Avalanche DER / DER++ used in the first preprint).

These are REFERENCE rows only. They run in Avalanche's own training loop, whose memory dynamics and
losses differ from the online reservoir used by every other method (for DER/DER++ the Avalanche
buffer is filled at the END of each experience, so nothing is replayed during the first one; the
in-house ``der``/``derpp`` methods follow the original online algorithm instead).
"""
from __future__ import annotations

import time
from typing import Dict

import numpy as np
import torch
from torch import nn

from .data import DataBundle, eval_accuracy
from .model import build_model
from .utils import count_flops, count_params


def _classes():
    try:
        from avalanche.training.supervised import DER, EWC, LwF
    except ImportError:                                           # pragma: no cover - older layouts
        from avalanche.training import DER, EWC, LwF
    return {"ewc": EWC, "lwf": LwF, "der_native": DER, "derpp_native": DER}


def run_native(method: str, cfg, bench, data: DataBundle, device: torch.device, num_workers: int = 0) -> Dict:
    """Train with an Avalanche strategy and return the accuracy matrix and resource usage."""
    if data.avalanche_train_exps is None:
        raise ValueError(f"{method} needs the official Avalanche stream (not available for the irregular "
                         "stream, Permuted MNIST, synthetic data or development splits)")
    cls = _classes()[method]
    model = build_model(cfg, data.input_shape, data.n_classes).to(device)
    opt = (torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.9) if cfg.optimizer == "sgd"
           else torch.optim.Adam(model.parameters(), lr=cfg.lr))
    kw = dict(model=model, optimizer=opt, criterion=nn.CrossEntropyLoss(), train_mb_size=bench.batch_size,
              train_epochs=bench.epochs, eval_mb_size=256, device=device, evaluator=None, eval_every=-1)
    if method == "ewc":
        kw.update(ewc_lambda=cfg.ewc_lambda, mode="separate")
    elif method == "lwf":
        kw.update(alpha=cfg.lwf_alpha, temperature=cfg.lwf_temperature)
    else:
        kw.update(mem_size=cfg.memory_size, batch_size_mem=cfg.replay_batch, alpha=cfg.der_alpha, beta=cfg.der_beta)
    try:
        strategy = cls(**kw)
    except TypeError as exc:                                      # pragma: no cover - API drift
        raise RuntimeError(f"the Avalanche constructor for {method} differs from v0.6.0: {exc}") from exc

    T = len(data.avalanche_train_exps)
    R = np.zeros((T, len(data.test_sets)))
    resources = []
    t0 = time.perf_counter()
    for i, exp in enumerate(data.avalanche_train_exps):
        strategy.train(exp, num_workers=num_workers)
        R[i] = [eval_accuracy(strategy.model, te, device) for te in data.test_sets]
        resources.append({"experience": i, "parameters": count_params(strategy.model),
                          "inference_flops_per_sample": count_flops(strategy.model, data.input_shape, device)})
        print(f"  [{method}] exp {i + 1}/{T} seen-mean={R[i, :i + 1].mean():.4f}", flush=True)
    p = count_params(strategy.model)
    f = resources[-1]["inference_flops_per_sample"]
    summary = {"params_initial": p, "params_final": p, "params_stepweighted_mean": float(p),
               "params_experience_mean": float(p), "flops_initial": f, "flops_final": f,
               "inference_flops_experience_mean": float(np.mean([r["inference_flops_per_sample"] for r in resources])),
               "n_expansions": 0, "n_proposals": 0, "n_policy_accepted": 0, "n_budget_rejected": 0, "n_probes": 0}
    return {"R": R, "experiences": resources, "summary": summary, "wall_seconds": time.perf_counter() - t0}
