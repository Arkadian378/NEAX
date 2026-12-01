"""NEAXTrainer: the online loop of the paper.

    Detect  ->  Verify (acceptance policy)  ->  Budget  ->  Grow + Consolidate

The same class also runs every non-growing baseline (Naive, Replay, static networks) and every
growth control (detector only, random acceptance, scheduled / random / head-only growth): they only
differ in the config (``enable_expansion``, ``trigger``, ``verifier_policy``, ``block_variant``), so
all methods share the same online loss, optimiser, replay sampling and consolidation code.

Observational computations (MC-dropout uncertainty, CKA, counterfactual probes) run inside
``isolated_rng_state`` and are therefore invisible to the training trajectory: a proposal that is
rejected leaves the run bit-identical to a run in which it was never made.
"""
from __future__ import annotations

import copy
import time
from collections import deque
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .acceptance import EVIDENCE_POLICIES, make_policy
from .blocks import estimate_block_cost, make_block
from .consolidation import ConsolidationManager
from .detector import ExpansionController
from .growth_init import gradmax_fanin
from .memory import ReservoirMemory
from .signals import global_drift, uncertainty_mean
from .utils import count_flops, count_params, freeze, get_device, isolated_rng_state
from .verifier import counterfactual_probe, probe_pools


class NEAXTrainer:
    def __init__(self, model, cfg, input_shape: Sequence[int]):
        self.cfg = cfg
        self.input_shape = tuple(input_shape)
        self.device = get_device(cfg.device)
        self.model = model.to(self.device)
        self.mem = ReservoirMemory(cfg.memory_size, seed=cfg.seed, device=self.device)
        self.consolidation = ConsolidationManager(cfg)

        self.growth = bool(cfg.enable_expansion)
        self.adaptive = self.growth and cfg.trigger == "controller"
        self.controller = ExpansionController(cfg) if self.adaptive else None
        self.policy = make_policy(cfg) if self.adaptive else None
        self.forced_steps: List[int] = sorted(int(s) for s in cfg.schedule_steps) if (
            self.growth and cfg.trigger == "schedule") else []
        self._forced_i = 0

        self.p0 = count_params(self.model)
        self.f0 = count_flops(self.model, self.input_shape, self.device)

        self.t = 0
        self.anchor = None
        self.probe_x: Optional[torch.Tensor] = None
        self.u_hist: Deque[float] = deque(maxlen=cfg.u_window)
        self.recent: Deque[Tuple[torch.Tensor, torch.Tensor]] = deque(maxlen=cfg.recent_batches)
        self.recent_ids: Deque[torch.Tensor] = deque(maxlen=cfg.recent_batches)   # only with stream ids

        self.log: List[Dict] = []              # one entry per detector checkpoint
        self.events: List[Dict] = []           # accepted + inserted expansions
        self.probe_records: List[Dict] = []    # every kappa measurement
        self.online_updates = 0
        self.extra_updates = 0                 # consolidation + adaptation updates
        self.probe_updates = 0                 # temporary-branch updates of the verifier
        self.probe_sample_grads = 0            # ... and the samples they processed (wide pools cost more per update)
        self.n_proposals = 0                   # detector proposals that reached the acceptance policy
        self.n_policy_accepted = 0
        self.n_budget_rejected = 0
        self.opt = None
        self._rebuild_optimizer()

    # ------------------------------------------------------------------ optimiser
    def _make_optimizer(self, params):
        params = list(params)
        if self.cfg.optimizer == "sgd":
            return torch.optim.SGD(params, lr=self.cfg.lr, momentum=0.9)
        return torch.optim.Adam(params, lr=self.cfg.lr)

    def _rebuild_optimizer(self) -> None:
        """New optimiser over all trainable parameters, keeping the moments of existing ones."""
        old = self.opt
        params = [p for p in self.model.parameters() if p.requires_grad]
        new = self._make_optimizer(params)
        if old is not None:
            for p in params:
                if p in old.state:
                    new.state[p] = old.state[p]
        self.opt = new

    # ---------------------------------------------------------------------- step
    accepts_ids = True                     # the runner may pass stream identifiers (probe_dedup_by_id)

    def step(self, x: torch.Tensor, y: torch.Tensor, ids: Optional[torch.Tensor] = None) -> float:
        """One ordinary online update on the minibatch ``(x, y)`` (+ a replay minibatch).

        ``ids`` (optional) identify the images of the stream; they are only used to build disjoint probe pools.
        """
        cfg = self.cfg
        x, y = x.to(self.device), y.to(self.device).long()

        # Prequential uncertainty of the incoming batch, before it is learned (observational).
        if (self.adaptive and self.anchor is not None and cfg.uncertainty_signal != "none"
                and self.t % cfg.u_every == 0):
            with isolated_rng_state():
                self.u_hist.append(uncertainty_mean(self.model, x, cfg.mc_samples, cfg.uncertainty_signal))

        self.model.train()
        if cfg.lambda_replay > 0 and len(self.mem) > 0:
            xr, yr = self.mem.sample(cfg.replay_batch)
            logits = self.model(torch.cat([x, xr], dim=0))
            loss = F.cross_entropy(logits[: len(x)], y) + cfg.lambda_replay * F.cross_entropy(logits[len(x):], yr)
        else:
            loss = F.cross_entropy(self.model(x), y)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.online_updates += 1

        self.mem.update(x.detach(), y, ids=ids)
        self.recent.append((x.detach(), y))
        if ids is not None:
            self.recent_ids.append(ids.detach().long().cpu())
        self.t += 1

        if self.adaptive:
            if self.anchor is None and self.t >= cfg.warmup_steps and len(self.mem) >= 1:
                self._init_anchor()
            elif self.anchor is not None and self.t % cfg.checkpoint_every == 0:
                self._checkpoint()
        elif self.growth and self._forced_i < len(self.forced_steps) and self.t >= self.forced_steps[self._forced_i]:
            self._forced_i += 1
            self._scheduled_expansion()
        return float(loss.detach())

    needs_train_accuracy = False

    def end_experience(self, idx: int, n_experiences: int, train_acc: Optional[float] = None) -> None:
        """Hook called by the runner after each experience (only the DEN/DER adapters use it)."""

    # --------------------------------------------------------------------- anchor
    def _init_anchor(self) -> None:
        self.anchor = copy.deepcopy(self.model)
        self.anchor.eval()
        freeze(self.anchor)
        self.probe_x, _ = self.mem.get_probe_set(self.cfg.probe_size)

    # ----------------------------------------------------------------- budget
    def _block_cost(self) -> Tuple[int, float]:
        return estimate_block_cost(self.cfg.block_variant, self.model.feat_dim, self.cfg.growth_width)

    def _budget_status(self, dP: int, dF: float) -> Dict:
        """Hard resource feasibility (Stage III). Independent of kappa."""
        cfg = self.cfg
        p_now = count_params(self.model)
        f_now = count_flops(self.model, self.input_shape, self.device)
        reasons = []
        if cfg.max_expansions is not None and len(self.events) >= cfg.max_expansions:
            reasons.append("max_expansions")
        if cfg.max_params is not None and p_now + int(dP) > int(cfg.max_params):
            reasons.append("max_params")
        if cfg.max_flops is not None and f_now + float(dF) > float(cfg.max_flops):
            reasons.append("max_flops")
        return {"feasible": not reasons, "reasons": reasons,
                "params_after_est": int(p_now + int(dP)), "flops_after_est": float(f_now + float(dF))}

    # ---------------------------------------------------------------- checkpoint
    def _checkpoint(self) -> None:
        cfg = self.cfg
        if cfg.uncertainty_signal != "none" and len(self.u_hist) == 0:
            return
        u = sum(self.u_hist) / len(self.u_hist) if len(self.u_hist) else 0.0
        d = global_drift(self.model, self.anchor, self.probe_x) if cfg.use_drift else 0.0
        dec = self.controller.update(u, d)
        dec.update(step=self.t, params=count_params(self.model))
        self.log.append(dec)
        if dec["propose"]:
            self._handle_proposal(dec)

    def _run_probe(self) -> Dict:
        """Matched counterfactual probe (isolated RNG, nothing is installed in the deployed net)."""
        cfg = self.cfg
        rids = list(self.recent_ids) if len(self.recent_ids) == len(self.recent) else None
        rx, ry, ox, oy, removed = probe_pools(list(self.recent), self.mem, cfg, self.t, rids)
        with isolated_rng_state():
            cand = make_block(cfg.block_variant, self.model.feat_dim, cfg.growth_width, cfg.block_dropout).to(self.device)
            # a sequential policy (kappa_z / kappa_adaptive with probe_max_steps) may continue the probe until decided
            stop_fn = self.policy.can_stop if (self.policy.sequential and cfg.probe_max_steps > 0) else None
            out = counterfactual_probe(self.model, cand, rx, ry, ox, oy, cfg, source_optimizer=self.opt,
                                       seed=cfg.seed + self.t, gradmax=(cfg.block_init == "gradmax"),
                                       stop_fn=stop_fn)
        out["duplicates_removed"] = int(removed)
        # two temporary branches, each performing as many gradient updates as the probe actually ran
        steps = int(out.get("steps", cfg.probe_steps))
        self.probe_updates += 2 * steps
        self.probe_sample_grads += 2 * steps * (int(out.get("n_train_recent", 0)) + int(out.get("n_train_replay", 0)))
        return out

    def _handle_proposal(self, dec: Dict) -> None:
        """Detector proposed growth: acceptance policy -> budget -> expansion."""
        cfg = self.cfg
        self.n_proposals += 1
        probe = None
        if self.policy.needs_probe or cfg.probe_always_run:
            probe = self._run_probe()
        if self.policy.needs_probe:
            decision = self.policy.decide_probe(probe)
        else:
            decision = self.policy.decide()
        record = {"step": self.t, "policy": self.policy.name, "accepted": bool(decision.accepted),
                  "capacity_supported": bool(decision.capacity_supported),
                  "retention_ok": bool(decision.retention_ok), "reason": decision.reason,
                  "detector_score": dec["score"]}
        if probe is not None:
            record.update(probe)
            self.probe_records.append(record)
        self.log[-1].update(proposal=True, policy_accepted=bool(decision.accepted), policy_reason=decision.reason)
        if not decision.accepted:
            self.controller.reject_probe()
            return
        self.n_policy_accepted += 1

        dP, dF = self._block_cost()
        budget = self._budget_status(dP, dF)
        self.log[-1].update(budget_feasible=bool(budget["feasible"]), budget_reasons=list(budget["reasons"]))
        if not budget["feasible"]:
            self.n_budget_rejected += 1
            self.controller.reject_budget()
            return
        self._expand(dec, record if probe is not None else None, decision)

    def _scheduled_expansion(self) -> None:
        """Growth at a pre-computed step (control methods): budget check, then the same expansion."""
        dP, dF = self._block_cost()
        budget = self._budget_status(dP, dF)
        self.log.append({"step": self.t, "scheduled": True, "budget_feasible": bool(budget["feasible"]),
                         "budget_reasons": list(budget["reasons"])})
        if not budget["feasible"]:
            self.n_budget_rejected += 1
            return
        self._expand(None, None, None)

    # ------------------------------------------------------------------- expansion
    def _expand(self, dec: Optional[Dict], probe_record: Optional[Dict], decision) -> Dict:
        cfg = self.cfg
        t0 = time.time()
        width = cfg.growth_width
        mem_x, mem_y = self.mem.get_all()
        k = min(cfg.n_consolidation_samples, len(mem_x))
        idx = torch.randperm(len(mem_x), device=mem_x.device)[:k]
        cons_x, cons_y = mem_x[idx], mem_y[idx]
        eval_x, eval_y = self.mem.sample(min(512, len(self.mem)))

        params_before = count_params(self.model)
        block = make_block(cfg.block_variant, self.model.feat_dim, width, cfg.block_dropout).to(self.device)
        if cfg.block_init == "gradmax":
            recent_x = torch.cat([b[0] for b in list(self.recent)[-4:]], dim=0)
            recent_y = torch.cat([b[1] for b in list(self.recent)[-4:]], dim=0)
            gradmax_fanin(self.model, block, torch.cat([recent_x, cons_x]), torch.cat([recent_y, cons_y]))
        out = self.consolidation.run(self.model, self.mem, list(self.recent), cons_x, cons_y, block,
                                     eval_x, eval_y, seed=cfg.seed + self.t)
        params_after = count_params(self.model)
        self.extra_updates += int(out["extra_updates"])

        self._rebuild_optimizer()                      # new parameters, old moments kept
        if self.adaptive:
            self._init_anchor()
            self.controller.reset_statistics()
            self.controller.start_cooldown()
            self.u_hist.clear()

        event = {"step": self.t, "width": width, "variant": cfg.block_variant, "init": cfg.block_init,
                 "params_before": params_before, "params_after": params_after,
                 "delta_params": params_after - params_before, "seconds": time.time() - t0,
                 "trigger": cfg.trigger}
        if dec is not None:
            event.update(detector_score=dec["score"], u=dec["u"], d=dec["d"])
        if probe_record is not None:
            event.update({f"probe_{k}": v for k, v in probe_record.items() if isinstance(v, (int, float, bool))})
        event.update(out)
        self.events.append(event)
        if self.log:
            self.log[-1].update(expanded=True)
        return event

    # -------------------------------------------------------------------- summary
    def summary(self) -> Dict:
        probes = self.probe_records
        decided = [r for r in probes if r.get("policy") in EVIDENCE_POLICIES]
        return {
            "steps": self.t,
            "online_updates": self.online_updates,
            "extra_updates": self.extra_updates,
            "probe_gradient_updates": self.probe_updates,
            "probe_sample_gradients": self.probe_sample_grads,
            "total_gradient_updates": self.online_updates + self.extra_updates,
            "total_compute_gradient_updates": self.online_updates + self.extra_updates + self.probe_updates,
            "n_proposals": self.n_proposals,
            "n_policy_accepted": self.n_policy_accepted,
            "n_budget_rejected": self.n_budget_rejected,
            "n_probes": len(probes),
            "probe_accept_rate": (sum(bool(r["accepted"]) for r in decided) / len(decided)) if decided else float("nan"),
            "mean_probe_kappa": (sum(float(r["kappa"]) for r in probes) / len(probes)) if probes else float("nan"),
            "n_expansions": len(self.events),
            "params_initial": self.p0,
            "params_final": count_params(self.model),
            "flops_initial": self.f0,
            "flops_final": count_flops(self.model, self.input_shape, self.device),
        }
