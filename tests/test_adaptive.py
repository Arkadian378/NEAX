"""Adaptive-horizon (MCTS-inspired) verifier: decision rule, configuration, registry (torch-free)."""
import itertools
from types import SimpleNamespace

from neax import acceptance as A
from neax import methods as M
from neax import protocol as P
from neax import resolve as R
from neax import tuning as T
from neax.config import NEAXConfig, make_config


def _cfg(**kw):
    base = dict(verifier_policy="kappa_adaptive", seed=0, random_seed_offset=7919, probe_min_gain=0.0,
                probe_old_tolerance=0.02, probe_retention_veto=True, probe_z=1.0, probe_progress_tol=0.0,
                probe_patience=1, probe_max_steps=200, random_n_accept=None, random_n_proposals=None, random_p=None)
    base.update(kw)
    return SimpleNamespace(**base)


def _p(trace, se=0.01, kr=0.0, steps=None):
    return {"kappa": trace[-1], "kappa_trace": list(trace), "kappa_se": se, "kappa_replay": kr,
            "steps": steps}


def test_linear_horizons_end_exactly_at_the_cap():
    assert A.probe_checkpoints(40, 200, 20) == [40, 60, 80, 100, 120, 140, 160, 180, 200]
    assert A.probe_checkpoints(40, 110, 30) == [40, 70, 100, 110]
    assert A.probe_checkpoints(40, 40, 20) == [40]
    assert A.probe_checkpoints(40, 160) == [40, 80, 160]            # step 0: the doubling of verifier v2


def test_resolved_is_accepted_and_stops_the_search():
    p = A.make_policy(_cfg())
    assert p.name == "kappa_adaptive" and p.sequential and p.needs_probe
    d = p.decide_probe(_p([0.03], se=0.01))                         # 0.03 - 0.01 > 0 at the first horizon
    assert d.accepted and d.reason == "accepted" and p.can_stop(_p([0.03], se=0.01))


def test_a_growing_but_unresolved_advantage_keeps_the_search_going():
    p = A.make_policy(_cfg())
    assert not p.can_stop(_p([0.001], se=0.01))                     # first look: nothing to compare yet
    assert not p.can_stop(_p([0.001, 0.004], se=0.01))              # still widening
    assert not p.can_stop(_p([-0.02, -0.01, 0.0], se=0.01))         # negative but improving: promising
    d = p.decide_probe(_p([0.001, 0.004, 0.006], se=0.01, steps=200))
    assert not d.accepted and d.reason == "unresolved_at_cap"


def test_saturation_without_gain_rejects_early():
    p = A.make_policy(_cfg())
    tr = [0.004, 0.006, 0.0055]                                     # stopped improving
    assert p.can_stop(_p(tr, se=0.01))
    d = p.decide_probe(_p(tr, se=0.01))
    assert not d.accepted and d.reason == "saturated_without_gain"
    p2 = A.make_policy(_cfg(probe_patience=2))                      # one more chance with patience 2
    assert not p2.can_stop(_p(tr, se=0.01)) and p2.can_stop(_p(tr + [0.005], se=0.01))
    p3 = A.make_policy(_cfg(probe_progress_tol=0.005))              # progress must exceed the tolerance
    assert p3.can_stop(_p([0.0, 0.004], se=0.01))


def test_stalls_counts_against_the_best_value_not_the_last_one():
    s = A.AdaptiveHorizonRule.stalls
    assert s([0.1], 0.0) == 0 and s([], 0.0) == 0
    assert s([0.0, 0.01, 0.005, 0.009], 0.0) == 2                   # 0.009 < best 0.01
    assert s([0.0, 0.01, 0.005, 0.02], 0.0) == 0


def test_retention_veto_wins_and_resolution_is_monotone_in_z():
    p = A.make_policy(_cfg())
    d = p.decide_probe(_p([0.2], se=0.01, kr=-0.05))
    assert not d.accepted and d.reason == "old_retention" and p.can_stop(_p([0.2], kr=-0.05))
    acc = [A.make_policy(_cfg(probe_z=z)).decide_probe(_p([0.025], se=0.01)).accepted for z in (0, 1, 2, 2.6, 4)]
    assert acc == [True, True, True, False, False]
    for k, se in itertools.product([-0.1, 0.0, 0.01, 0.1], [0.0, float("nan"), None]):
        A.make_policy(_cfg()).decide_probe({"kappa": k, "kappa_replay": 0.0, "kappa_se": se})   # never raises


def test_config_validation():
    ok = dict(verifier_policy="kappa_adaptive", probe_z=1.0, probe_horizon_step=20, probe_max_steps=200)
    make_config(**ok)
    for bad in (dict(ok, probe_horizon_step=0), dict(ok, probe_max_steps=40), dict(ok, probe_patience=0),
                dict(ok, probe_progress_tol=-1.0), dict(verifier_policy="kappa", probe_horizon_step=20),
                dict(verifier_policy="kappa_z", probe_patience=2)):
        try:
            make_config(**bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_new_options_at_default_keep_old_fingerprints():
    b = P.get_benchmark("synthetic")
    cfg, _ = R.resolve_config(b, "neax", 0, None, {}, "cpu", None)
    d = cfg.to_dict()
    for k in ("probe_horizon_step", "probe_progress_tol", "probe_patience", "probe_dedup_by_id"):
        d.pop(k)
    old = NEAXConfig.from_dict({**NEAXConfig().to_dict(), **d})
    assert R.run_fingerprint(b, "neax", 0, cfg, [], None, None) == R.run_fingerprint(b, "neax", 0, old, [], None, None)
    on, _ = R.resolve_config(b, "neax", 0, None, {"probe_dedup_by_id": True}, "cpu", None)
    assert R.run_fingerprint(b, "neax", 0, on, [], None, None) != R.run_fingerprint(b, "neax", 0, cfg, [], None, None)


def test_registry_and_controls_are_anchored_on_neax_adaptive():
    ctrl = sorted(n for n, s in M.METHODS.items() if s.anchor and s.anchor_method == "neax_adaptive")
    assert ctrl == ["adaptive_random_exact", "adaptive_random_matched", "adaptive_static_final_channels",
                    "adaptive_static_final_feat"]
    assert P.order_methods(["replay", "adaptive_random_exact"])[0] == "neax_adaptive"
    b = P.get_benchmark("synthetic")
    a = {"params_final": 9000, "n_expansions": 2, "n_proposals": 5, "n_policy_accepted": 2}
    c, _ = R.resolve_config(b, "adaptive_random_exact", 0, None, {}, "cpu", a)
    assert (c.verifier_policy, c.random_n_accept, c.random_n_proposals) == ("random_exact", 2, 5)
    c, n = R.resolve_config(b, "adaptive_random_matched", 0, None, {}, "cpu", a)
    assert n == 2 and c.trigger == "schedule"
    fc = {"methods": {"neax_adaptive": {"probe_z": 2.0}}}
    assert R.resolve_config(b, "neax_adaptive_z0", 0, fc)[0].probe_z == 0.0    # the ablation keeps z = 0
    assert R.resolve_config(b, "neax_adaptive_iddedup", 0, fc)[0].probe_z == 2.0
    assert "e7_adaptive" in P.EXPERIMENTS


def test_tuning_group():
    g = T.grids({"default": {}})["adaptive"]
    assert list(g)[0] == "paper_threshold" and T.method_of("adaptive") == "neax_adaptive"
    assert T.config_file_for("adaptive", {"probe_z": 1.0}, {"growth_width": 16}) == \
        {"all": {"growth_width": 16}, "methods": {"neax_adaptive": {"probe_z": 1.0}}}
    base = dict(M.get("neax_adaptive").overrides)
    for ov in g.values():
        make_config(**{**base, **ov})
