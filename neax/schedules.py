"""Calendars for *forced* growth events (torch-free).

NEAX decides *when* to grow with its detector/verifier. The control baselines instead grow at
pre-computed steps, with the same operator and the same consolidation:

* ``evenly_spaced``  - fixed positions at 1/(n+1), 2/(n+1), ... of the stream ("Scheduled growth");
* ``random_steps``   - positions drawn uniformly at random, independently of the model outcome.

Both are restricted to *checkpoint steps* (multiples of ``checkpoint_every`` after the warm-up),
the only moments at which a growth decision can be taken in the online loop.
"""
from __future__ import annotations

import math
from typing import List, Sequence

import numpy as np


def total_online_steps(dataset_sizes: Sequence[int], batch_size: int, epochs_by_exp: Sequence[int]) -> int:
    """Number of ordinary online updates of the whole stream (last partial batch counts as a step)."""
    return int(sum(math.ceil(n / batch_size) * ep for n, ep in zip(dataset_sizes, epochs_by_exp)))


def checkpoint_grid(n_steps: int, warmup: int, every: int) -> List[int]:
    """All steps ``s`` with ``s % every == 0``, ``s > warmup`` and ``s < n_steps``."""
    first = math.ceil((warmup + 1) / every) * every
    return list(range(first, n_steps, every))


def evenly_spaced(n_steps: int, count: int, warmup: int, every: int) -> List[int]:
    """``count`` growth steps at fractions 1/(count+1), ..., count/(count+1) of the stream.

    Each target is moved *forward* to the next free valid checkpoint.
    """
    if count < 0:
        raise ValueError("count must be nonnegative")
    if count == 0 or n_steps <= warmup + every:
        return []
    grid = checkpoint_grid(n_steps, warmup, every)
    if len(grid) < count:
        raise ValueError(f"only {len(grid)} checkpoints available for {count} scheduled expansions")
    picks: List[int] = []
    for i in range(count):
        wanted = (i + 1) / (count + 1) * n_steps
        free = [g for g in grid if g not in picks]
        later = [g for g in free if g >= wanted]
        picks.append(min(later) if later else max(free))
    return sorted(picks)


def random_steps(n_steps: int, count: int, warmup: int, every: int, seed: int) -> List[int]:
    """``count`` distinct checkpoint steps drawn uniformly at random (reproducible per seed)."""
    if count < 0:
        raise ValueError("count must be nonnegative")
    if count == 0 or n_steps <= warmup + every:
        return []
    grid = checkpoint_grid(n_steps, warmup, every)
    if len(grid) < count:
        raise ValueError(f"only {len(grid)} checkpoints available for {count} random expansions")
    rng = np.random.default_rng(int(seed) + 93817)
    return sorted(int(x) for x in rng.choice(grid, size=count, replace=False))
