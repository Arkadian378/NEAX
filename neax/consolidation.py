"""Stage IV: consolidation after an accepted expansion.

    1. teacher f^- = frozen copy of the network *before* insertion;
    2. insert the (function-preserving) block;
    3. consolidation (N_c updates): backbone and old blocks frozen, new block + classifier train;
    4. adaptation (N_a updates): the last backbone stage is also unfrozen at 0.1x the learning rate;

    L = CE_cur + lambda_R * CE_{rep u C} + beta_KD * KD(teacher || student on rep u C)
        + gamma_r * L_repr(student vs teacher features on C)

``C`` is a small random subset of the reservoir (the selector of the first preprint was a random
sampler as well; there is no "critical sample" selection in the method).
"""
from __future__ import annotations

import copy
import random
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import eval_mode, evaluate_memory, freeze


def kd_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, T: float = 2.0) -> torch.Tensor:
    """L_KD = T^2 KL(p_T^- || p_T^+), averaged over the batch."""
    n = min(student_logits.shape[1], teacher_logits.shape[1])
    log_ps = F.log_softmax(student_logits[:, :n] / T, dim=-1)
    pt = F.softmax(teacher_logits[:, :n] / T, dim=-1)
    return (T * T) * F.kl_div(log_ps, pt, reduction="batchmean")


class ReprLoss(nn.Module):
    """|| Pi h+ - sg[Pi h-] ||^2 averaged over samples, with a FIXED random projection Pi.

    A trainable shared projection could collapse to zero and make the loss trivial.
    """

    def __init__(self, d: int, proj_dim: int = 64, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("proj", torch.randn(d, proj_dim, generator=g) / (proj_dim ** 0.5))

    def forward(self, h_new: torch.Tensor, h_old: torch.Tensor) -> torch.Tensor:
        h_old = h_old.detach()
        return ((h_new @ self.proj - h_old @ self.proj) ** 2).sum(dim=-1).mean()


class ConsolidationManager:
    def __init__(self, cfg):
        self.cfg = cfg
        self._repr = None

    def _get_repr(self, d: int, device) -> ReprLoss:
        if self._repr is None or self._repr.proj.shape[0] != d:
            self._repr = ReprLoss(d, self.cfg.repr_proj_dim, self.cfg.seed).to(device)
        return self._repr

    @staticmethod
    def _set_modes(model, block, train_stages: Sequence[nn.Module] = ()) -> None:
        """BatchNorm and old blocks in eval mode; new block, pre-classifier dropout and (when
        unfrozen) the last backbone stages in train mode."""
        model.eval()
        block.train()
        model.drop.train()
        for s in train_stages:
            s.train()

    def _loss(self, model, teacher, h_teacher_c, xs, ys, xr, yr, cx, cy):
        cfg = self.cfg
        ns = len(xs)
        logits, h = model.forward_with_embed(torch.cat([xs, xr, cx], dim=0))
        ce_cur = F.cross_entropy(logits[:ns], ys)
        rep_logits = logits[ns:]
        ce_rep = F.cross_entropy(rep_logits, torch.cat([yr, cy], dim=0))
        loss = ce_cur + cfg.lambda_replay * ce_rep
        if cfg.beta_kd > 0:
            with torch.no_grad():
                t_logits = teacher(torch.cat([xr, cx], dim=0))
            loss = loss + cfg.beta_kd * kd_loss(rep_logits, t_logits, cfg.temperature)
        if cfg.gamma_repr > 0:
            loss = loss + cfg.gamma_repr * self._get_repr(h.shape[-1], h.device)(h[ns + len(xr):], h_teacher_c)
        return loss

    def _train_stage(self, model, teacher, h_teacher_c, recent, mem, cx, cy, optimizer, steps,
                     train_stages, block, rng: random.Random) -> int:
        for _ in range(steps):
            self._set_modes(model, block, train_stages)
            xs, ys = recent[rng.randrange(len(recent))]
            xr, yr = mem.sample(self.cfg.replay_batch)
            loss = self._loss(model, teacher, h_teacher_c, xs, ys, xr, yr, cx, cy)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return steps

    def run(self, model, mem, recent: List[Tuple[torch.Tensor, torch.Tensor]], cons_x: torch.Tensor,
            cons_y: torch.Tensor, block, eval_x: torch.Tensor, eval_y: torch.Tensor, seed: int = 0) -> Dict:
        """Insert ``block`` into ``model`` and consolidate. ``recent`` is a list of (x, y) batches.

        Returns diagnostics. ``memory_*`` are measured on a reservoir sample that the consolidation
        also trains on: they check function preservation at insertion, not generalisation.
        """
        cfg = self.cfg
        if len(recent) == 0:
            raise ValueError("`recent` is empty: consolidation needs current-stream batches")
        rng = random.Random(seed)

        teacher = copy.deepcopy(model)
        teacher.eval()
        freeze(teacher)
        with torch.no_grad():
            h_teacher_c = teacher.embed(cons_x)

        out: Dict = {}
        out["memory_loss_before"], out["memory_acc_before"] = evaluate_memory(model, eval_x, eval_y)
        model.add_block(block)
        out["memory_loss_after_insert"], out["memory_acc_after_insert"] = evaluate_memory(model, eval_x, eval_y)

        # consolidation: everything frozen but the new block and the classifier
        block_params = [p for p in block.parameters() if p.requires_grad]
        for p in model.parameters():
            p.requires_grad_(False)
        stage1 = block_params + list(model.head.parameters())
        for p in stage1:
            p.requires_grad_(True)
        opt = torch.optim.Adam(stage1, lr=cfg.lr_new)
        n1 = self._train_stage(model, teacher, h_teacher_c, recent, mem, cons_x, cons_y, opt,
                               cfg.consolidation_steps, (), block, rng)

        # adaptation: additionally unfreeze the last backbone stage(s) at a reduced learning rate
        n2 = 0
        if cfg.adaptation_steps > 0:
            stages = model.backbone.stages()
            r = max(0, min(cfg.unfreeze_last, len(stages)))
            old_stages = stages[len(stages) - r:] if r > 0 else []
            old_params = [p for s in old_stages for p in s.parameters()]
            for p in old_params:
                p.requires_grad_(True)
            groups = [{"params": block_params + list(model.head.parameters()), "lr": cfg.lr_new}]
            if old_params:
                groups.append({"params": old_params, "lr": cfg.lr_new * cfg.lr_old_ratio})
            opt2 = torch.optim.Adam(groups)
            n2 = self._train_stage(model, teacher, h_teacher_c, recent, mem, cons_x, cons_y, opt2,
                                   cfg.adaptation_steps, old_stages, block, rng)

        # everything is trainable again for the ordinary online updates
        for p in model.parameters():
            p.requires_grad_(True)
        model.train()
        out["memory_loss_after"], out["memory_acc_after"] = evaluate_memory(model, eval_x, eval_y)
        out["extra_updates"] = n1 + n2
        return out
