import itertools
import random
from types import SimpleNamespace

from neax import acceptance as A


def _cfg(**kw):
    base = dict(verifier_policy="kappa", seed=0, random_seed_offset=7919, probe_min_gain=-0.01,
                probe_old_tolerance=0.02, probe_retention_veto=True, probe_z=0.0, random_n_accept=None,
                random_n_proposals=None, random_p=None)
    base.update(kw)
    return SimpleNamespace(**base)


def test_kappa_rule_thresholds():
    p = A.make_policy(_cfg())
    assert p.decide(0.0, 0.0).accepted
    assert p.decide(-0.009, 0.0).accepted
    d = p.decide(-0.011, 0.0)
    assert not d.accepted and d.reason == "insufficient_marginal_gain" and not d.capacity_supported
    d = p.decide(0.05, -0.021)
    assert not d.accepted and d.reason == "old_retention" and d.capacity_supported and not d.retention_ok
    assert p.decide(0.05, -0.02).accepted                # boundary is inclusive for the veto
    assert not p.decide(-0.01, 0.0).accepted             # kappa must be strictly above the threshold


def test_retention_veto_can_be_disabled():
    p = A.make_policy(_cfg(probe_retention_veto=False))
    assert p.decide(0.05, -1.0).accepted


def test_always_accept_needs_no_probe():
    p = A.make_policy(_cfg(verifier_policy="always"))
    assert not p.needs_probe and p.decide().accepted


def test_random_exact_hits_exact_count_for_any_seed():
    for seed in range(50):
        n_prop, n_acc = 12, 5
        p = A.RandomExact(n_acc, n_prop, seed)
        res = [p.decide().accepted for _ in range(n_prop)]
        assert sum(res) == n_acc, (seed, res)


def test_random_exact_is_uniform_over_subsets():
    # every one of the C(5,2)=10 subsets should appear with frequency ~ 1/10
    counts = {}
    n_trials = 20000
    for seed in range(n_trials):
        p = A.RandomExact(2, 5, seed)
        key = tuple(i for i in range(5) if p.decide().accepted)
        counts[key] = counts.get(key, 0) + 1
    assert len(counts) == 10
    for c in counts.values():
        assert abs(c / n_trials - 0.1) < 0.012, counts


def test_random_exact_beyond_horizon_and_degenerate():
    p = A.RandomExact(3, 3, 0)
    assert [p.decide().accepted for _ in range(3)] == [True, True, True]
    assert not p.decide().accepted                        # more proposals than the anchor had
    p = A.RandomExact(0, 4, 0)
    assert not any(p.decide().accepted for _ in range(4))
    p = A.RandomExact(9, 4, 0)                             # cannot accept more than proposals
    assert sum(p.decide().accepted for _ in range(4)) == 4


def test_random_bernoulli_rate_and_cap():
    p = A.RandomBernoulli(0.3, seed=1)
    n = sum(p.decide().accepted for _ in range(20000))
    assert abs(n / 20000 - 0.3) < 0.02
    p = A.RandomBernoulli(1.0, seed=1, cap=4)
    assert sum(p.decide().accepted for _ in range(10)) == 4
    for bad in (-0.1, 1.1):
        try:
            A.RandomBernoulli(bad)
        except ValueError:
            continue
        raise AssertionError


def test_random_policies_do_not_touch_global_rng():
    random.seed(123)
    before = random.getstate()
    p = A.RandomExact(2, 6, 5)
    for _ in range(6):
        p.decide()
    assert random.getstate() == before


def test_make_policy_requires_counts():
    for name in ("random_exact", "random_bernoulli"):
        try:
            A.make_policy(_cfg(verifier_policy=name))
        except ValueError:
            continue
        raise AssertionError(name)
    p = A.make_policy(_cfg(verifier_policy="random_exact", random_n_accept=2, random_n_proposals=5))
    assert isinstance(p, A.RandomExact)


# ----------------------------------------------------------------------------- verifier v2 (kappa_z)
def _probe(kappa, kappa_replay=0.0, se=0.01):
    return {"kappa": kappa, "kappa_replay": kappa_replay, "kappa_se": se}


def test_probe_checkpoints():
    assert A.probe_checkpoints(40) == [40] and A.probe_checkpoints(40, 0) == [40]
    assert A.probe_checkpoints(40, 40) == [40]                         # nothing to extend
    assert A.probe_checkpoints(40, 160) == [40, 80, 160]
    assert A.probe_checkpoints(40, 200) == [40, 80, 160, 200]          # the last horizon is exactly max_steps
    assert A.probe_checkpoints(40, 100) == [40, 80, 100]
    assert A.probe_checkpoints(40, 60) == [40, 60]


def test_kappa_z_with_z0_is_exactly_the_kappa_rule():
    legacy = A.make_policy(_cfg())
    kz = A.make_policy(_cfg(verifier_policy="kappa_z", probe_z=0.0))
    assert kz.name == "kappa_z" and kz.needs_probe and kz.sequential and not legacy.sequential
    ks = [-0.2, -0.011, -0.01, -0.009, 0.0, 0.004, 0.05]
    for k, kr, se in itertools.product(ks, [-0.5, -0.021, -0.02, 0.0, 0.1], [0.0, 0.003, 0.05, float("nan"), None]):
        a, b = legacy.decide(k, kr), kz.decide_probe(_probe(k, kr, se))
        assert (a.accepted, a.capacity_supported, a.retention_ok, a.reason) == \
               (b.accepted, b.capacity_supported, b.retention_ok, b.reason), (k, kr, se)
        assert kz.can_stop(_probe(k, kr, se))                          # z = 0: always decided at the first horizon
        c = kz.decide(k, kr)
        assert (c.accepted, c.reason) == (a.accepted, a.reason)


def test_kappa_z_needs_the_interval_to_clear_the_threshold():
    p = A.make_policy(_cfg(verifier_policy="kappa_z", probe_z=1.0, probe_min_gain=0.0))
    d = p.decide_probe(_probe(0.03, 0.0, 0.01))                       # 0.03 - 0.01 > 0: demonstrated
    assert d.accepted and d.reason == "accepted" and p.can_stop(_probe(0.03, 0.0, 0.01))
    d = p.decide_probe(_probe(0.02, 0.0, 0.02))                       # lower end exactly 0: not strictly above
    assert not d.accepted and d.reason == "insufficient_marginal_gain" and not d.capacity_supported
    assert not p.can_stop(_probe(0.02, 0.0, 0.02))                    # but the optimistic end is positive: unresolved
    assert p.can_stop(_probe(-0.05, 0.0, 0.01))                       # hopeless: even kappa + SE <= 0
    assert not p.decide_probe(_probe(-0.05, 0.0, 0.01)).accepted
    d = p.decide_probe(_probe(0.2, -0.03, 0.01))                      # evidence yes, retention veto
    assert not d.accepted and d.reason == "old_retention" and d.capacity_supported and not d.retention_ok
    assert p.can_stop(_probe(0.2, -0.03, 0.01))                       # a vetoed proposal is decided: stop early
    assert p.decide_probe(_probe(0.2, -0.02, 0.01)).accepted          # veto boundary inclusive, as for kappa


def test_kappa_z_is_monotone_in_z_and_treats_a_missing_se_as_zero():
    k, se = 0.025, 0.01
    verdicts = [A.make_policy(_cfg(verifier_policy="kappa_z", probe_z=z, probe_min_gain=0.0))
                .decide_probe(_probe(k, 0.0, se)).accepted for z in (0.0, 1.0, 2.0, 2.4, 2.6, 4.0)]
    assert verdicts == [True, True, True, True, False, False]         # accepted until kappa - z*SE reaches 0
    p = A.make_policy(_cfg(verifier_policy="kappa_z", probe_z=3.0, probe_min_gain=0.0))
    assert p.decide_probe(_probe(0.001, 0.0, float("nan"))).accepted  # no SE available: plain kappa rule
    assert p.decide_probe({"kappa": 0.001, "kappa_replay": 0.0}).accepted


def test_kappa_z_validation_and_default_hooks():
    try:
        A.KappaZRule(z=-1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("negative z must be refused")
    base = A.make_policy(_cfg())                                       # fixed-horizon policies ignore the hooks
    assert base.can_stop(_probe(0.0)) and not base.sequential
    assert base.decide_probe(_probe(0.0, 0.0, 99.0)).accepted
