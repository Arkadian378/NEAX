"""Reservoir memory (no task identifiers).

Standard reservoir sampling over the stream of *samples* (not of distinct images: with several
epochs per experience an image is offered to the reservoir once per epoch). Optionally stores the
logits that the model produced when the sample was inserted (needed by Dark Experience Replay).

All randomness comes from a private ``random.Random`` so that sampling the memory for monitoring
(``get_probe_set``) can be done without disturbing the replay sequence of the run.
"""
from __future__ import annotations

import random
from typing import Optional, Tuple

import torch


class ReservoirMemory:
    def __init__(self, capacity: int, seed: int = 0, device: Optional[torch.device] = None,
                 store_logits: bool = False):
        self.capacity = int(capacity)
        self.device = device
        self.store_logits = bool(store_logits)
        self.size = 0
        self.n_seen = 0
        self.x: Optional[torch.Tensor] = None
        self.y: Optional[torch.Tensor] = None
        self.z: Optional[torch.Tensor] = None
        self.ids: Optional[torch.Tensor] = None      # stream identifier of every stored image (-1: unknown)
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return self.size

    def _lazy_init(self, x: torch.Tensor, logits: Optional[torch.Tensor]) -> None:
        dev = self.device or x.device
        self.x = torch.zeros((self.capacity, *x.shape[1:]), dtype=x.dtype, device=dev)
        self.y = torch.zeros(self.capacity, dtype=torch.long, device=dev)
        self.ids = torch.full((self.capacity,), -1, dtype=torch.long, device=dev)
        if self.store_logits:
            if logits is None:
                raise ValueError("this memory stores logits: pass them to update()")
            self.z = torch.zeros((self.capacity, logits.shape[1]), dtype=logits.dtype, device=dev)

    @torch.no_grad()
    def update(self, x: torch.Tensor, y: torch.Tensor, logits: Optional[torch.Tensor] = None,
               ids: Optional[torch.Tensor] = None) -> None:
        """Offer a minibatch to the reservoir (one reservoir decision per sample). ``ids`` (optional) are stream
        identifiers of the images; they never change the reservoir decisions."""
        if self.capacity <= 0:
            return
        if self.x is None:
            self._lazy_init(x, logits)
        for i in range(len(x)):
            if self.size < self.capacity:
                idx = self.size
                self.size += 1
            else:
                j = self._rng.randint(0, self.n_seen)          # inclusive bounds
                if j >= self.capacity:
                    self.n_seen += 1
                    continue
                idx = j
            self.x[idx] = x[i].to(self.x.device)
            self.y[idx] = y[i].to(self.y.device)
            self.ids[idx] = int(ids[i]) if ids is not None else -1
            if self.store_logits:
                self.z[idx] = logits[i].detach().to(self.z.device)
            self.n_seen += 1

    def _indices(self, n: int):
        n = min(n, self.size)
        return torch.as_tensor(self._rng.sample(range(self.size), n), device=self.x.device)

    def sample(self, n: int, with_logits: bool = False):
        """Random subset without replacement (at most ``size`` elements)."""
        if self.size == 0 or n <= 0:
            raise ValueError("empty memory or n <= 0")
        idx = self._indices(n)
        if with_logits:
            return self.x[idx], self.y[idx], self.z[idx]
        return self.x[idx], self.y[idx]

    def get_all(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.x[: self.size], self.y[: self.size]

    def get_ids(self) -> Optional[torch.Tensor]:
        return None if self.ids is None else self.ids[: self.size]

    def get_probe_set(self, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Random subset (copied) WITHOUT advancing the replay-sampling RNG.

        The CKA probe set is chosen when an anchor is created; making that choice must not alter the
        later replay minibatches, otherwise merely monitoring would change the training trajectory.
        """
        n = min(n, self.size)
        state = self._rng.getstate()
        try:
            idx_list = self._rng.sample(range(self.size), n)
        finally:
            self._rng.setstate(state)
        idx = torch.as_tensor(idx_list, device=self.x.device)
        return self.x[idx].clone(), self.y[idx].clone()
