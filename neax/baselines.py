"""Comparison learners that are not the NEAX trainer.

``DERTrainer``            Dark Experience Replay (DER) and DER++ [Buzzega et al., 2020] on the SAME
                          online reservoir, optimiser, batch sizes and network as the Replay baseline;
                          logits are stored at insertion time, as in the original method.
``AdaptedGrowthTrainer``  DEN-style and DER-expand-style compact-network adaptations. They follow the
                          *principle* (selective neuron growth with frozen old units; frozen feature
                          branches with a new branch per experience), NOT the original algorithms
                          (no timestamped semantic-drift splitting, no channel pruning / auxiliary head).
                          Do not report them as the original DEN / DER.

Every learner exposes the interface used by the runner:
``step(x, y)``, ``end_experience(idx, n_experiences, train_acc)``, ``summary()``, ``events``,
``probe_records``, ``log``, ``model``, ``t`` and ``needs_train_accuracy``.
"""
from __future__ import annotations

import copy
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .memory import ReservoirMemory
from .model import build_backbone
from .utils import count_flops, count_params, get_device, isolated_rng_state


def _optimizer(cfg, params):
    params = [p for p in params if p.requires_grad]
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=0.9)
    return torch.optim.Adam(params, lr=cfg.lr)


def _summary(learner, n_expansions: int, extra: Optional[Dict] = None) -> Dict:
    out = {
        "steps": learner.t, "online_updates": learner.online_updates, "extra_updates": 0,
        "probe_gradient_updates": 0, "total_gradient_updates": learner.online_updates,
        "total_compute_gradient_updates": learner.online_updates,
        "n_proposals": 0, "n_policy_accepted": 0, "n_budget_rejected": 0, "n_probes": 0,
        "probe_accept_rate": float("nan"), "mean_probe_kappa": float("nan"),
        "n_expansions": n_expansions, "params_initial": learner.p0,
        "params_final": count_params(learner.model), "flops_initial": learner.f0,
        "flops_final": count_flops(learner.model, learner.input_shape, learner.device),
    }
    if extra:
        out.update(extra)
    return out


# --------------------------------------------------------------------------------- DER / DER++
class DERTrainer:
    """loss = CE(current) + alpha * MSE(logits(x_mem), z_mem) [+ beta * CE(x_mem2, y_mem2) for DER++].

    Current, memory and (DER++) second memory batches go through the network in ONE forward pass
    (like the Replay baseline, so BatchNorm statistics are computed the same way). The first memory
    batch supplies the stored logits z_mem; for DER++ the CE term uses an independently drawn batch.
    """

    needs_train_accuracy = False

    def __init__(self, model, cfg, input_shape: Sequence[int]):
        self.cfg = cfg
        self.input_shape = tuple(input_shape)
        self.device = get_device(cfg.device)
        self.model = model.to(self.device)
        self.mem = ReservoirMemory(cfg.memory_size, seed=cfg.seed, device=self.device, store_logits=True)
        self.opt = _optimizer(cfg, self.model.parameters())
        self.t = 0
        self.online_updates = 0
        self.events: List[Dict] = []
        self.probe_records: List[Dict] = []
        self.log: List[Dict] = []
        self.p0 = count_params(self.model)
        self.f0 = count_flops(self.model, self.input_shape, self.device)

    def step(self, x: torch.Tensor, y: torch.Tensor) -> float:
        cfg = self.cfg
        x, y = x.to(self.device), y.to(self.device).long()
        self.model.train()
        n = len(x)
        batches = [x]
        have_mem = len(self.mem) > 0
        if have_mem:
            xa, _, za = self.mem.sample(cfg.replay_batch, with_logits=True)
            batches.append(xa)
            if cfg.der_beta > 0:
                xb, yb = self.mem.sample(cfg.replay_batch)
                batches.append(xb)
        logits = self.model(torch.cat(batches, dim=0))
        loss = F.cross_entropy(logits[:n], y)
        if have_mem:
            na = len(xa)
            loss = loss + cfg.der_alpha * F.mse_loss(logits[n: n + na], za)
            if cfg.der_beta > 0:
                loss = loss + cfg.der_beta * F.cross_entropy(logits[n + na:], yb)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.online_updates += 1
        self.mem.update(x.detach(), y, logits=logits[:n].detach())     # logits as produced for this batch
        self.t += 1
        return float(loss.detach())

    def end_experience(self, idx: int, n_experiences: int, train_acc: Optional[float] = None) -> None:
        pass

    def summary(self) -> Dict:
        return _summary(self, 0)


# ------------------------------------------------------------------ DEN-style / DER-expand-style
class DENInspiredModel(nn.Module):
    """Backbone + groups of feature neurons; growing adds a group copied from the previous one
    (old groups are frozen) and appends zero columns to the classifier (exact function preservation)."""

    def __init__(self, input_shape, n_classes, cfg):
        super().__init__()
        self.backbone = build_backbone(cfg.backbone, input_shape, cfg.feat_dim, cfg.backbone_width_mult,
                                       cfg.channels, cfg.feat)
        self.feat_dim = self.backbone.feat_dim
        self.groups = nn.ModuleList([nn.Linear(self.feat_dim, cfg.den_initial_neurons)])
        self.head = nn.Linear(cfg.den_initial_neurons, n_classes)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        h = self.backbone(x)
        z = torch.cat([F.relu(layer(h)) for layer in self.groups], dim=1)
        return self.head(self.dropout(z))

    def add_neurons(self, n: int) -> None:
        prev = self.groups[-1]
        layer = nn.Linear(self.feat_dim, n).to(self.head.weight.device)
        with torch.no_grad():
            for k in range(n):
                j = k % prev.out_features
                layer.weight[k].copy_(prev.weight[j])
                layer.bias[k].copy_(prev.bias[j])
        old = self.head
        head = nn.Linear(old.in_features + n, old.out_features).to(old.weight.device)
        with torch.no_grad():
            head.weight[:, : old.in_features].copy_(old.weight)
            head.bias.copy_(old.bias)
            head.weight[:, old.in_features:].zero_()
        for group in self.groups:
            for p in group.parameters():
                p.requires_grad_(False)
        self.groups.append(layer)
        self.head = head

    def sparse_penalty(self):
        if len(self.groups) <= 1:
            return self.head.weight.new_zeros(())
        return self.head.weight[:, -self.groups[-1].out_features:].abs().mean()


class DERInspiredModel(nn.Module):
    """One frozen feature branch per past experience + a new trainable branch; concatenated features."""

    def __init__(self, input_shape, n_classes, cfg):
        super().__init__()
        self.cfg, self.input_shape = cfg, tuple(input_shape)
        first = self._new_backbone()
        self.branches = nn.ModuleList([first])
        self.head = nn.Linear(first.feat_dim, n_classes)
        self.dropout = nn.Dropout(cfg.dropout)
        self.channel_masks = nn.ParameterList([nn.Parameter(torch.ones(first.feat_dim))])

    def _new_backbone(self):
        c = self.cfg
        return build_backbone(c.backbone, self.input_shape, c.feat_dim, c.backbone_width_mult, c.channels, c.feat)

    def forward(self, x):
        zs = [b(x) * m for b, m in zip(self.branches, self.channel_masks)]
        return self.head(self.dropout(torch.cat(zs, dim=1)))

    def add_branch(self) -> None:
        for b in self.branches:
            b.eval()
            for p in b.parameters():
                p.requires_grad_(False)
        for m in self.channel_masks:
            m.requires_grad_(False)
        dev = self.head.weight.device
        new = self._new_backbone().to(dev)
        old = self.head
        head = nn.Linear(old.in_features + new.feat_dim, old.out_features).to(dev)
        with torch.no_grad():
            head.weight[:, : old.in_features].copy_(old.weight)
            head.bias.copy_(old.bias)
            head.weight[:, old.in_features:].zero_()
        self.branches.append(new)
        self.channel_masks.append(nn.Parameter(torch.ones(new.feat_dim, device=dev)))
        self.head = head

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            for b in self.branches[:-1]:
                b.eval()                   # frozen branches keep their BatchNorm statistics
        return self

    def sparse_penalty(self):
        return self.channel_masks[-1].abs().mean()


class AdaptedGrowthTrainer:
    """Online reservoir learner with growth at experience boundaries (training-only statistics).

    Same online batches, replay sampling and CE objective as the Replay baseline. DEN-style grows a
    neuron group when the *training* accuracy on the experience just learned is below a threshold;
    DER-expand-style adds a branch after every experience. Hard budgets (``max_params``,
    ``max_expansions``) are the same as for NEAX; the last experience never triggers growth.
    """

    def __init__(self, model, cfg, input_shape: Sequence[int], method: str):
        if method not in ("den_style", "der_expand_style"):
            raise ValueError(method)
        self.cfg, self.method = cfg, method
        self.input_shape = tuple(input_shape)
        self.device = get_device(cfg.device)
        self.model = model.to(self.device)
        self.needs_train_accuracy = method == "den_style"
        self.mem = ReservoirMemory(cfg.memory_size, seed=cfg.seed, device=self.device)
        self.opt = _optimizer(cfg, self.model.parameters())
        self.t = 0
        self.online_updates = 0
        self.events: List[Dict] = []
        self.probe_records: List[Dict] = []
        self.log: List[Dict] = []
        self.p0 = count_params(self.model)
        self.f0 = count_flops(self.model, self.input_shape, self.device)

    def _rebuild_optimizer(self) -> None:
        old = self.opt
        self.opt = _optimizer(self.cfg, self.model.parameters())
        for p in self.model.parameters():
            if p.requires_grad and p in old.state:
                self.opt.state[p] = old.state[p]

    def step(self, x: torch.Tensor, y: torch.Tensor) -> float:
        cfg = self.cfg
        x, y = x.to(self.device), y.to(self.device).long()
        self.model.train()
        if cfg.lambda_replay > 0 and len(self.mem) > 0:
            xr, yr = self.mem.sample(cfg.replay_batch)
            logits = self.model(torch.cat((x, xr), 0))
            loss = F.cross_entropy(logits[: len(x)], y) + cfg.lambda_replay * F.cross_entropy(logits[len(x):], yr)
        else:
            loss = F.cross_entropy(self.model(x), y)
        sparse = cfg.den_sparse if self.method == "den_style" else cfg.der_expand_sparse
        loss = loss + sparse * self.model.sparse_penalty()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.mem.update(x.detach(), y)
        self.online_updates += 1
        self.t += 1
        return float(loss.detach())

    def _grow(self) -> None:
        if self.method == "den_style":
            self.model.add_neurons(self.cfg.den_growth_neurons)
        else:
            self.model.add_branch()

    def end_experience(self, idx: int, n_experiences: int, train_acc: Optional[float] = None) -> None:
        cfg = self.cfg
        if idx == n_experiences - 1:
            return
        if self.method == "den_style" and (train_acc is None or train_acc >= cfg.den_train_acc_threshold):
            return
        if cfg.max_expansions is not None and len(self.events) >= cfg.max_expansions:
            return
        before = count_params(self.model)
        with isolated_rng_state():                       # size of the grown model, measured on a copy
            probe = copy.deepcopy(self.model)
            if self.method == "den_style":
                probe.add_neurons(cfg.den_growth_neurons)
            else:
                probe.add_branch()
            after = count_params(probe)
            flops_after = count_flops(probe, self.input_shape, self.device)
            del probe
        if cfg.max_params is not None and after > cfg.max_params:
            return
        if cfg.max_flops is not None and flops_after > cfg.max_flops:
            return
        self._grow()
        self._rebuild_optimizer()
        self.events.append({"step": self.t, "experience": idx, "variant": self.method,
                            "params_before": before, "params_after": count_params(self.model),
                            "delta_params": count_params(self.model) - before,
                            "train_accuracy_before": train_acc})

    def summary(self) -> Dict:
        return _summary(self, len(self.events),
                        {"adapter_disclosure": "DEN/DER-inspired adaptation, NOT the original algorithm"})
