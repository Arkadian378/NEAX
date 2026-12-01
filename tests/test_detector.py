import math

from neax.config import make_config
from neax.detector import ExpansionController, RunningNorm


def test_running_norm_warmup_then_zscore():
    n = RunningNorm(momentum=0.9, clip=5.0, warmup=3, abs_floor=0.02, rel_floor=0.1)
    assert n(1.0) == 0.0 and n(1.0) == 0.0 and n(1.0) == 0.0            # warm-up returns 0
    assert n.ready and abs(n.mean - 1.0) < 1e-12
    z = n.zscore(2.0)
    assert z == 5.0                                                     # clipped
    assert abs(n.zscore(1.0)) < 1e-9


def test_running_norm_uses_previous_statistics():
    n = RunningNorm(momentum=0.9, clip=100.0, warmup=2, abs_floor=0.0, rel_floor=0.0)
    n.update(0.0); n.update(2.0)                                        # mean 1, var 1
    z = n(3.0)                                                          # (3-1)/1
    assert abs(z - 2.0) < 1e-9
    assert n.mean > 1.0                                                 # updated afterwards


def test_running_norm_floor_prevents_blow_up():
    n = RunningNorm(momentum=0.98, clip=5.0, warmup=3, abs_floor=0.02, rel_floor=0.1)
    for _ in range(3):
        n(0.5)
    assert abs(n.zscore(0.5 + 0.01) - 0.01 / 0.05) < 1e-9              # std floored at 0.1*|mean| = 0.05


def _controller(**kw):
    base = dict(norm_warmup=2, q_consecutive=2, cooldown_checkpoints=4, tau_high=0.6, tau_low=0.25)
    base.update(kw)
    return ExpansionController(make_config(**base))


def _warm(c):
    for _ in range(2):
        c.update(0.1, 0.1)


def test_proposal_needs_q_consecutive_checkpoints():
    c = _controller()
    _warm(c)
    r1 = c.update(5.0, 5.0)
    assert not r1["propose"] and c.consecutive == 1
    r2 = c.update(5.0, 5.0)
    assert r2["propose"] and not r2["armed"]                           # disarmed after proposing


def test_hysteresis_rearms_only_below_tau_low():
    c = _controller(ema_rho=0.0)                                       # no smoothing of u: easier to reason about
    _warm(c)
    assert c.update(5.0, 5.0)["score"] > 0.6                           # spike
    c.armed = False                                                    # as after a proposal
    r = c.update(5.0, 5.0)
    assert r["score"] > 0.6 and not r["armed"] and c.consecutive == 0  # high score does not re-arm
    r = c.update(0.1, 0.1)
    assert r["score"] < 0.25 and r["armed"]                            # low score re-arms


def test_probe_rejection_keeps_controller_armed_with_short_cooldown():
    c = _controller()
    c.reject_probe()
    assert c.armed and c.cooldown_left == 2 and c.consecutive == 0     # cooldown 4 // 2


def test_budget_rejection_requires_rearming():
    c = _controller()
    c.reject_budget()
    assert not c.armed and c.cooldown_left == 2


def test_cooldown_blocks_proposals_then_expires():
    c = _controller(cooldown_checkpoints=3)
    _warm(c)
    c.start_cooldown()
    c.armed = True                                                      # isolate the cooldown effect
    seen = [c.update(5.0, 5.0)["propose"] for _ in range(6)]
    assert not any(seen[:3]) and any(seen[3:])


def test_weights_are_renormalised_and_signals_optional():
    c = _controller(w_u=0.2, w_d=0.2)
    assert abs(c.w_u - 0.5) < 1e-12 and abs(c.w_d - 0.5) < 1e-12
    c = _controller(uncertainty_signal="none")
    assert c.w_u == 0.0 and c.w_d == 1.0
    out = c.update(123.0, 0.3)
    assert out["u_hat"] == 0.0


def test_reset_statistics_restarts_warmup():
    c = _controller()
    _warm(c)
    assert c.norm_u.ready
    c.reset_statistics()
    assert not c.norm_u.ready and c.u_bar is None
    assert not c.update(9.0, 9.0)["ready"]
