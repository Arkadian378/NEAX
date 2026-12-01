"""Stage I controller: *when* to investigate additional capacity (torch-free).

At every checkpoint the trainer passes two scalars:

    u_t  mean BALD (or predictive entropy) of the recent stream minibatches   (uncertainty)
    d_t  1 - CKA between current and anchor features on a fixed reservoir sample (representation drift)

Each is smoothed/standardised by a running normaliser and combined into the detector score

    D_t = w_u * u_hat_t + w_d * d_hat_t                                         (paper Eq. 7)

A *proposal* requires D_t > tau_high for q consecutive eligible checkpoints; the controller is
disarmed after each proposal and re-armed only when D_t < tau_low (hysteresis); a cooldown follows
every accepted expansion (and a shorter one after a rejection).

The module does not import torch: it operates on floats, so it is unit-tested without a GPU stack.
"""
from __future__ import annotations

import math
from typing import Dict, Optional


class RunningNorm:
    """Running z-score: Welford statistics during warm-up, then exponential moving statistics.

    The standard deviation is floored (absolute and relative to |mean|) so that an almost constant
    signal (e.g. CKA drift right after the anchor was refreshed) is not magnified. The z-score of a
    new observation uses the *previous* statistics, so a spike is not absorbed by its own mean.
    """

    def __init__(self, momentum: float = 0.98, clip: float = 5.0, warmup: int = 5,
                 abs_floor: float = 0.02, rel_floor: float = 0.1):
        self.momentum = momentum
        self.clip = clip
        self.warmup = warmup
        self.abs_floor = abs_floor
        self.rel_floor = rel_floor
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.var = 0.0

    @property
    def ready(self) -> bool:
        return self.n >= self.warmup

    def zscore(self, x: float) -> float:
        if not self.ready:
            return 0.0
        std = max(math.sqrt(max(self.var, 0.0)), self.rel_floor * abs(self.mean), self.abs_floor)
        return float(min(max((x - self.mean) / std, -self.clip), self.clip))

    def update(self, x: float) -> None:
        self.n += 1
        if self.n <= self.warmup:                       # Welford (population variance)
            delta = x - self.mean
            self.mean += delta / self.n
            self.m2 += delta * (x - self.mean)
            self.var = self.m2 / self.n
        else:                                           # exponentially weighted mean / variance
            diff = x - self.mean
            self.mean += (1.0 - self.momentum) * diff
            self.var = self.momentum * (self.var + (1.0 - self.momentum) * diff * diff)

    def __call__(self, x: float) -> float:
        z = self.zscore(x)
        self.update(x)
        return z


class ExpansionController:
    """Hysteresis + persistence + cooldown state machine around the detector score."""

    def __init__(self, cfg):
        self.cfg = cfg
        make = lambda: RunningNorm(cfg.norm_momentum, cfg.z_clip, cfg.norm_warmup,
                                   cfg.norm_abs_floor, cfg.norm_rel_floor)
        self.norm_u = make()
        self.norm_d = make()
        self.u_bar: Optional[float] = None
        self.armed = True
        self.consecutive = 0
        self.cooldown_left = 0
        self.n_checkpoints = 0

        wu = cfg.w_u if cfg.uncertainty_signal != "none" else 0.0
        wd = cfg.w_d if cfg.use_drift else 0.0
        if wu + wd <= 0:
            raise ValueError("no active signal in the detector")
        self.w_u, self.w_d = wu / (wu + wd), wd / (wu + wd)    # weights are renormalised to sum to 1

    # ------------------------------------------------------------------ state changes
    def reset_statistics(self) -> None:
        """After an accepted expansion the anchor changes, so the signal statistics restart."""
        self.norm_u.reset()
        self.norm_d.reset()
        self.u_bar = None
        self.consecutive = 0

    def start_cooldown(self) -> None:
        self.cooldown_left = self.cfg.cooldown_checkpoints
        self.armed = False

    def reject_probe(self) -> None:
        """Verifier said "not now": short cooldown, detector may propose again without re-arming.

        A negative probe means extra capacity is not useful *at this moment*, not that the anomaly
        disappeared, so the controller stays armed.
        """
        self.cooldown_left = max(1, self.cfg.cooldown_checkpoints // 2)
        self.armed = True
        self.consecutive = 0

    def reject_budget(self) -> None:
        """Budget said no: short cooldown and the usual hysteresis re-arming (score < tau_low)."""
        self.cooldown_left = max(1, self.cfg.cooldown_checkpoints // 2)
        self.armed = False
        self.consecutive = 0

    # --------------------------------------------------------------------- decision
    def update(self, u: float, d: float) -> Dict:
        """Process one checkpoint; returns the signals, the score and the proposal flag."""
        cfg = self.cfg
        self.n_checkpoints += 1
        self.u_bar = u if self.u_bar is None else cfg.ema_rho * self.u_bar + (1.0 - cfg.ema_rho) * u

        u_hat = self.norm_u(self.u_bar) if self.w_u > 0 else 0.0
        d_hat = self.norm_d(d) if self.w_d > 0 else 0.0
        ready = (self.norm_u.ready or self.w_u == 0) and (self.norm_d.ready or self.w_d == 0)
        score = self.w_u * u_hat + self.w_d * d_hat

        in_cooldown = self.cooldown_left > 0
        if in_cooldown:
            self.cooldown_left -= 1
        if (not self.armed) and score < cfg.tau_low:
            self.armed = True

        if ready and self.armed and not in_cooldown and score > cfg.tau_high:
            self.consecutive += 1
        else:
            self.consecutive = 0

        propose = self.consecutive >= cfg.q_consecutive
        if propose:
            self.consecutive = 0
            self.armed = False
        return {
            "u": float(u), "u_bar": float(self.u_bar), "d": float(d),
            "u_hat": float(u_hat), "d_hat": float(d_hat), "score": float(score),
            "propose": bool(propose), "ready": bool(ready),
            "armed": bool(self.armed), "cooldown": int(self.cooldown_left),
        }
