"""Acceptance policies of the growth proposal stage (torch-free).

NEAX = *detector proposes* -> *verifier accepts or rejects* -> budget check -> grow.
This module isolates the "verifier accepts or rejects" step so that the decision rule can be
swapped while everything else (detector, probe, budget, consolidation) stays identical:

``kappa``             the NEAX rule:  kappa > min_gain  and  kappa_replay >= -old_tolerance
``kappa_z``           evidence-based variant: kappa - z * SE(kappa) > min_gain (the interval, not the point
                      estimate, must clear the threshold), optionally with a sequential horizon: while the
                      decision is unresolved the probe is continued (r -> 2r -> ... -> max_steps) and a
                      still-unresolved proposal is REJECTED (parsimony). With z = 0 and no extension it
                      is exactly the ``kappa`` rule.
``kappa_adaptive``    adaptive-horizon (MCTS-inspired) variant: the probe is extended step by step
                      (r, r + s, r + 2s, ... up to a cap) only while the candidate keeps widening its
                      advantage; accept as soon as kappa - z * SE > min_gain ("resolved"), reject when
                      the advantage stops growing without being resolved ("saturated") or at the cap.
``always``            accept every proposal (detector only; the budget is the only brake)
``random_exact``      detector + *random* acceptance: exactly ``n_accept`` of the first
                      ``n_proposals`` proposals are accepted, chosen uniformly at random
                      (Knuth's selection sampling). Used with ``n_accept`` / ``n_proposals`` taken
                      from the NEAX run of the same seed, i.e. *the same number of expansions*.
``random_bernoulli``  every proposal is accepted independently with probability ``p``
                      (``p`` = acceptance rate of the NEAX run of the same seed).

The random policies never look at kappa. They exist to answer a reviewer's question: with a
zero-output block and ``min_gain`` slightly below zero, is the verifier more than a random
brake on the growth frequency?

Random decisions use their own ``random.Random`` stream, so they cannot perturb training.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Decision:
    accepted: bool
    capacity_supported: bool   # did the *evidence* (kappa) clear the gain threshold? (always logged)
    retention_ok: bool         # did the replay validation loss stay within tolerance? (always logged)
    reason: str                # "accepted" | "insufficient_marginal_gain" | "old_retention" | "random_reject" | ...


class AcceptancePolicy:
    """Base class. ``needs_probe`` tells the trainer whether kappa must be computed to decide."""

    name = "base"
    needs_probe = True

    def evidence(self, kappa: float, kappa_replay: float, min_gain: float, old_tolerance: float,
                 retention_veto: bool = True):
        capacity = float(kappa) > float(min_gain)
        retention = (not retention_veto) or (float(kappa_replay) >= -float(old_tolerance))
        return capacity, retention

    def decide(self, kappa: Optional[float], kappa_replay: Optional[float]) -> Decision:  # pragma: no cover
        raise NotImplementedError

    # --- hooks used by the trainer (the defaults reproduce the fixed-horizon behaviour)
    sequential = False         # True: the probe may be continued while ``can_stop`` is False

    def can_stop(self, probe: Dict) -> bool:
        """Is the decision already determined by this (partial) probe result?"""
        return True

    def decide_probe(self, probe: Dict) -> Decision:
        """Decision from a probe result dict (``kappa``, ``kappa_replay``, ``kappa_se`` ...)."""
        return self.decide(probe["kappa"], probe["kappa_replay"])

    def state(self) -> Dict[str, float]:
        return {}


class KappaRule(AcceptancePolicy):
    """The NEAX acceptance test (Eq. 11 of the paper)."""

    name = "kappa"
    needs_probe = True

    def __init__(self, min_gain: float = -0.01, old_tolerance: float = 0.02, retention_veto: bool = True):
        self.min_gain = float(min_gain)
        self.old_tolerance = float(old_tolerance)
        self.retention_veto = bool(retention_veto)

    def decide(self, kappa, kappa_replay) -> Decision:
        capacity, retention = self.evidence(kappa, kappa_replay, self.min_gain, self.old_tolerance,
                                            self.retention_veto)
        if capacity and retention:
            reason = "accepted"
        elif not retention:
            reason = "old_retention"
        else:
            reason = "insufficient_marginal_gain"
        return Decision(capacity and retention, capacity, retention, reason)


def probe_checkpoints(steps: int, max_steps: int = 0, step: int = 0) -> List[int]:
    """Horizons at which the probe is evaluated.

    ``[r]`` (fixed horizon); ``r, 2r, 4r, ...`` ending exactly at ``max_steps`` (``step = 0``, verifier v2);
    ``r, r + step, r + 2 step, ...`` ending exactly at ``max_steps`` (``step > 0``, adaptive horizon).
    """
    out = [int(steps)]
    if max_steps and max_steps > steps:
        if step and step > 0:
            while out[-1] + step < max_steps:
                out.append(out[-1] + int(step))
        else:
            while out[-1] * 2 < max_steps:
                out.append(out[-1] * 2)
        out.append(int(max_steps))
    return out


class KappaZRule(AcceptancePolicy):
    """Evidence-based acceptance: the confidence interval of kappa must clear the threshold.

    ``capacity``   kappa - z * SE > min_gain          (benefit demonstrated at the chosen confidence)
    ``hopeless``   kappa + z * SE <= min_gain         (even the optimistic end does not reach the threshold)
    ``retention``  kappa_replay >= -old_tolerance     (unchanged from the kappa rule; point estimate)

    Accept iff capacity and retention. While the probe is neither accepted, nor hopeless, nor vetoed it is
    "unresolved": a sequential probe continues to the next horizon; at the last horizon an unresolved
    proposal is rejected. ``z = 0`` gives ``kappa > min_gain``, the plain kappa rule. A missing/NaN standard
    error is treated as 0. NOTE: looking at several horizons inflates the false-accept rate of a fixed z;
    select z with the sequential probe switched on (tune.py does).
    """

    name = "kappa_z"
    needs_probe = True
    sequential = True

    def __init__(self, min_gain: float = 0.0, z: float = 1.0, old_tolerance: float = 0.02,
                 retention_veto: bool = True):
        if z < 0:
            raise ValueError("z must be >= 0")
        self.min_gain = float(min_gain)
        self.z = float(z)
        self.old_tolerance = float(old_tolerance)
        self.retention_veto = bool(retention_veto)

    def _status(self, probe: Dict):
        kappa = float(probe["kappa"])
        se = probe.get("kappa_se")
        se = 0.0 if se is None or not math.isfinite(float(se)) else float(se)
        capacity = kappa - self.z * se > self.min_gain
        hopeless = kappa + self.z * se <= self.min_gain
        retention = (not self.retention_veto) or (float(probe["kappa_replay"]) >= -self.old_tolerance)
        return capacity, hopeless, retention

    def can_stop(self, probe: Dict) -> bool:
        capacity, hopeless, retention = self._status(probe)
        return capacity or hopeless or not retention

    def decide_probe(self, probe: Dict) -> Decision:
        capacity, _, retention = self._status(probe)
        if capacity and retention:
            reason = "accepted"
        elif not retention:
            reason = "old_retention"
        else:
            reason = "insufficient_marginal_gain"
        return Decision(capacity and retention, capacity, retention, reason)

    def decide(self, kappa, kappa_replay) -> Decision:
        return self.decide_probe({"kappa": kappa, "kappa_replay": kappa_replay, "kappa_se": 0.0})


class AdaptiveHorizonRule(AcceptancePolicy):
    """Adaptive-horizon verifier, inspired by the "expand the promising node" principle of MCTS.

    The probe is a small search over horizons: the two branches (fixed capacity / with the candidate block)
    are trained for ``r`` updates, evaluated, and the search is continued by ``step`` more updates only while
    the candidate is still *promising*, i.e. while its advantage kappa keeps growing. After each evaluation:

    ============  ==========================================================  =====================
    state         condition                                                   action
    ============  ==========================================================  =====================
    vetoed        kappa_replay < -old_tolerance                                stop, reject
    resolved      kappa - z * SE > min_gain                                    stop, ACCEPT
    saturated     kappa has not exceeded its best value by more than ``tol``   stop, reject
                  for ``patience`` consecutive extensions
    promising     otherwise                                                    extend the horizon
    (cap)         the last horizon is reached while still promising            reject
    ============  ==========================================================  =====================

    "Saturated" means that more optimisation no longer widens the gap between the grown and the fixed branch:
    the fixed network is keeping up, so the extra block is not what limits the loss. Growth is accepted only
    when the gap is *demonstrated* (the pessimistic end of the interval clears the threshold), never just
    because the grown branch's own loss stops falling. The rule only needs the trace of kappa over the horizons,
    which the probe passes in ``probe["kappa_trace"]`` before calling ``can_stop``; it keeps no state between
    proposals.

    Caveats (see docs/VERIFIER_ADAPTIVE.md): looking at several horizons inflates the false-accept rate of a
    fixed z (optional stopping), so z must be tuned with the adaptive horizon switched on; the SE ignores the
    variance of the two optimisation paths; and on ~150 + 150 training samples, long horizons measure how
    differently the two branches over-fit, not only capacity.
    """

    name = "kappa_adaptive"
    needs_probe = True
    sequential = True

    def __init__(self, min_gain: float = 0.0, z: float = 1.0, old_tolerance: float = 0.02,
                 retention_veto: bool = True, progress_tol: float = 0.0, patience: int = 1, max_steps: int = 0):
        if z < 0 or progress_tol < 0 or patience < 1:
            raise ValueError("need z >= 0, progress_tol >= 0, patience >= 1")
        self.min_gain = float(min_gain)
        self.z = float(z)
        self.old_tolerance = float(old_tolerance)
        self.retention_veto = bool(retention_veto)
        self.progress_tol = float(progress_tol)
        self.patience = int(patience)
        self.max_steps = int(max_steps)

    @staticmethod
    def stalls(trace: List[float], tol: float) -> int:
        """Consecutive evaluations at the end of ``trace`` that did not beat the best earlier value by > tol."""
        if not trace:
            return 0
        best, n = float(trace[0]), 0
        for k in trace[1:]:
            k = float(k)
            if k > best + tol:
                best, n = k, 0
            else:
                n += 1
        return n

    def _status(self, probe: Dict):
        kappa = float(probe["kappa"])
        se = probe.get("kappa_se")
        se = 0.0 if se is None or not math.isfinite(float(se)) else float(se)
        resolved = kappa - self.z * se > self.min_gain
        retention = (not self.retention_veto) or (float(probe["kappa_replay"]) >= -self.old_tolerance)
        trace = probe.get("kappa_trace") or [kappa]
        saturated = self.stalls(trace, self.progress_tol) >= self.patience
        return resolved, saturated, retention

    def can_stop(self, probe: Dict) -> bool:
        resolved, saturated, retention = self._status(probe)
        return resolved or saturated or not retention

    def decide_probe(self, probe: Dict) -> Decision:
        resolved, saturated, retention = self._status(probe)
        if resolved and retention:
            reason = "accepted"
        elif not retention:
            reason = "old_retention"
        elif saturated:
            reason = "saturated_without_gain"
        else:
            reason = "unresolved_at_cap"
        return Decision(resolved and retention, resolved, retention, reason)

    def decide(self, kappa, kappa_replay) -> Decision:
        return self.decide_probe({"kappa": kappa, "kappa_replay": kappa_replay, "kappa_se": 0.0})


class AlwaysAccept(AcceptancePolicy):
    """Detector-only ablation: no verification at all (the probe is not even run)."""

    name = "always"
    needs_probe = False

    def decide(self, kappa=None, kappa_replay=None) -> Decision:
        return Decision(True, True, True, "accepted")


class RandomBernoulli(AcceptancePolicy):
    """Accept each proposal independently with probability ``p`` (kappa is ignored)."""

    name = "random_bernoulli"
    needs_probe = False

    def __init__(self, p: float, seed: int = 0, cap: Optional[int] = None):
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be in [0, 1]")
        self.p = float(p)
        self.cap = None if cap is None else int(cap)
        self._rng = random.Random(int(seed))
        self.n_seen = 0
        self.n_accepted = 0

    def decide(self, kappa=None, kappa_replay=None) -> Decision:
        self.n_seen += 1
        under_cap = self.cap is None or self.n_accepted < self.cap
        accept = under_cap and (self._rng.random() < self.p)
        self.n_accepted += int(accept)
        return Decision(accept, True, True, "accepted" if accept else "random_reject")

    def state(self):
        return {"p": self.p, "n_seen": self.n_seen, "n_accepted": self.n_accepted}


class RandomExact(AcceptancePolicy):
    """Accept exactly ``n_accept`` of the first ``n_proposals`` proposals, uniformly at random.

    One-pass selection sampling: the i-th proposal (0-based) is accepted with probability
    ``(n_accept - chosen) / (n_proposals - i)``. Every subset of size ``n_accept`` of the first
    ``n_proposals`` proposals is equally likely. Proposals beyond ``n_proposals`` are rejected, so
    the realised number of expansions never exceeds ``n_accept``; it is smaller only if the run
    produces fewer than ``n_proposals`` proposals (this is logged by the runner).
    """

    name = "random_exact"
    needs_probe = False

    def __init__(self, n_accept: int, n_proposals: int, seed: int = 0):
        if n_accept < 0 or n_proposals < 0:
            raise ValueError("n_accept and n_proposals must be nonnegative")
        self.n_accept = int(min(n_accept, n_proposals))
        self.n_proposals = int(n_proposals)
        self._rng = random.Random(int(seed))
        self.n_seen = 0
        self.n_accepted = 0

    def decide(self, kappa=None, kappa_replay=None) -> Decision:
        i = self.n_seen
        self.n_seen += 1
        remaining_slots = self.n_proposals - i
        remaining_picks = self.n_accept - self.n_accepted
        if remaining_slots <= 0 or remaining_picks <= 0:
            accept = False
        else:
            accept = self._rng.random() < remaining_picks / remaining_slots
        self.n_accepted += int(accept)
        return Decision(accept, True, True, "accepted" if accept else "random_reject")

    def state(self):
        return {"n_accept": self.n_accept, "n_proposals": self.n_proposals,
                "n_seen": self.n_seen, "n_accepted": self.n_accepted}


POLICIES = ("kappa", "kappa_z", "kappa_adaptive", "always", "random_exact", "random_bernoulli")
EVIDENCE_POLICIES = ("kappa", "kappa_z", "kappa_adaptive")      # policies whose decision looks at kappa


def make_policy(cfg) -> AcceptancePolicy:
    """Build the policy selected by ``cfg.verifier_policy`` (a :class:`neax.config.NEAXConfig`)."""
    name = cfg.verifier_policy
    seed = int(cfg.seed) + int(cfg.random_seed_offset)
    if name == "kappa":
        return KappaRule(cfg.probe_min_gain, cfg.probe_old_tolerance, cfg.probe_retention_veto)
    if name == "kappa_z":
        return KappaZRule(cfg.probe_min_gain, cfg.probe_z, cfg.probe_old_tolerance, cfg.probe_retention_veto)
    if name == "kappa_adaptive":
        return AdaptiveHorizonRule(cfg.probe_min_gain, cfg.probe_z, cfg.probe_old_tolerance, cfg.probe_retention_veto,
                                   cfg.probe_progress_tol, cfg.probe_patience, cfg.probe_max_steps)
    if name == "always":
        return AlwaysAccept()
    if name == "random_exact":
        if cfg.random_n_accept is None or cfg.random_n_proposals is None:
            raise ValueError("random_exact needs random_n_accept and random_n_proposals "
                             "(taken from the NEAX run of the same seed)")
        return RandomExact(cfg.random_n_accept, cfg.random_n_proposals, seed)
    if name == "random_bernoulli":
        if cfg.random_p is None:
            raise ValueError("random_bernoulli needs random_p (acceptance rate of the NEAX run)")
        return RandomBernoulli(cfg.random_p, seed, cap=cfg.random_n_accept)
    raise ValueError(f"unknown verifier policy {name!r}; choose one of {POLICIES}")
