"""Continual-learning metrics (torch-free).

Convention: ``R[i, j]`` is the test accuracy on experience ``j`` after training on experiences
``0..i`` (shape T x T; entries with j > i are evaluated too but never used by the metrics below).

* ``average_accuracy`` (A_cl in the paper): mean over i of the mean of R[i, :i+1]
* ``final_accuracy``: mean of R[T-1, :]
* ``forgetting``: mean over j < T-1 of max(0, max_{j<=i<T-1} R[i, j] - R[T-1, j])
  (the per-experience gap is clamped at zero, so a task that *improves* after being learned does not
  produce negative forgetting; the first preprint mixed clamped and unclamped definitions)
* ``bwt``: mean over j < T-1 of R[T-1, j] - R[j, j]
* class-weighted versions weight each experience by its number of classes (irregular streams).
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np


def compute_cl_metrics(R, class_counts: Optional[Sequence[int]] = None) -> Dict[str, float]:
    R = np.asarray(R, dtype=float)
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError("R must be a square T x T matrix")
    T = R.shape[0]
    out: Dict[str, float] = {
        "average_accuracy": float(np.mean([R[i, : i + 1].mean() for i in range(T)])),
        "final_accuracy": float(R[T - 1].mean()),
    }
    if T > 1:
        out["forgetting"] = float(np.mean([
            max(0.0, float(R[j: T - 1, j].max() - R[T - 1, j])) for j in range(T - 1)
        ]))
        out["bwt"] = float(np.mean([R[T - 1, j] - R[j, j] for j in range(T - 1)]))
    else:
        out["forgetting"] = 0.0
        out["bwt"] = 0.0
    if class_counts is not None:
        w = np.asarray(class_counts, dtype=float)
        if len(w) != T or np.any(w <= 0):
            raise ValueError("class_counts must have T positive entries")
        out["class_weighted_average_accuracy"] = float(np.mean([
            np.average(R[i, : i + 1], weights=w[: i + 1]) for i in range(T)
        ]))
        out["class_weighted_final_accuracy"] = float(np.average(R[T - 1], weights=w))
    return out


def params_stepweighted_mean(p0: int, events: Sequence[dict], n_steps: int) -> float:
    """Mean parameter count weighted by online updates.

    An event at step ``s`` (insertion after the s-th update) changes the capacity from update
    ``s + 1`` on; ``event["params_after"]`` is the size after the insertion.
    """
    previous, current, total = 0, int(p0), 0
    for e in sorted(events, key=lambda ev: ev["step"]):
        s = int(e["step"])
        if s < previous or s > n_steps:
            raise ValueError("expansion events out of order or beyond the stream")
        total += (s - previous) * current
        current = int(e["params_after"])
        previous = s
    total += (n_steps - previous) * current
    return float(total / max(1, n_steps))
