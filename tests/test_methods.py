from neax import arch, methods as M
from neax.config import make_config

CIFAR = (3, 32, 32)


def test_every_method_override_is_a_valid_config():
    for name, spec in M.METHODS.items():
        if spec.family in ("internal", "der"):
            ov = {k: v for k, v in spec.overrides.items() if not k.startswith("_")}
            extra = {}
            if "verifier_policy" in ov and ov["verifier_policy"] == "random_exact":
                extra = dict(random_n_accept=1, random_n_proposals=2)
            if "verifier_policy" in ov and ov["verifier_policy"] == "random_bernoulli":
                extra = dict(random_p=0.5)
            make_config(**{**ov, **extra, **({"channels": 16, "feat": 64} if spec.anchor else {})})


def test_static_final_derivation_matches_anchor_params():
    summ = {"params_final": 34_356 + 6 * 1_224, "n_expansions": 6, "n_proposals": 11, "n_policy_accepted": 7}
    for name in ("static_final_uniform", "static_final_channels", "static_final_feat"):
        spec = M.get(name)
        ov = M.derive_overrides(spec, "cnn", 100, CIFAR, 0.5, 128, summ)
        p = arch.cnn_params(ov["channels"], ov["feat"], 100)
        assert abs(p - summ["params_final"]) / summ["params_final"] < 0.005, (name, ov, p)


def test_count_and_random_derivations():
    summ = {"params_final": 40_000, "n_expansions": 5, "n_proposals": 10, "n_policy_accepted": 6}
    assert M.derive_overrides(M.get("scheduled_matched"), "cnn", 100, CIFAR, 0.5, 128, summ) == {"_schedule_count": 5}
    ov = M.derive_overrides(M.get("neax_random_exact"), "cnn", 100, CIFAR, 0.5, 128, summ)
    assert ov == {"random_n_accept": 5, "random_n_proposals": 10}
    ov = M.derive_overrides(M.get("neax_random_bernoulli"), "cnn", 100, CIFAR, 0.5, 128, summ)
    assert abs(ov["random_p"] - 0.6) < 1e-12
    summ0 = {**summ, "n_proposals": 0, "n_policy_accepted": 0}
    assert M.derive_overrides(M.get("neax_random_bernoulli"), "cnn", 100, CIFAR, 0.5, 128, summ0)["random_p"] == 0.0


def test_anchor_missing_is_an_error():
    try:
        M.derive_overrides(M.get("static_final_feat"), "cnn", 100, CIFAR, 0.5, 128, None)
    except RuntimeError:
        return
    raise AssertionError


def test_non_anchor_methods_have_no_derived_overrides():
    assert M.derive_overrides(M.get("replay"), "cnn", 100, CIFAR, 0.5, 128, None) == {}


def test_controls_use_the_same_operator_as_neax_except_where_documented():
    neax = make_config(**M.get("neax").overrides)
    for name in ("scheduled3", "scheduled_matched", "random_matched"):
        c = make_config(**M.get(name).overrides)
        assert (c.block_variant, c.growth_width, c.consolidation_steps, c.adaptation_steps,
                c.beta_kd, c.gamma_repr, c.lambda_replay) == \
               (neax.block_variant, neax.growth_width, neax.consolidation_steps, neax.adaptation_steps,
                neax.beta_kd, neax.gamma_repr, neax.lambda_replay), name
    legacy = make_config(**M.get("scheduled_legacy").overrides)
    assert legacy.block_variant == "zero_gate" and legacy.growth_width == 32
    assert make_config(**M.get("headonly_matched").overrides).block_variant == "identity"
    assert make_config(**M.get("replay_lam1").overrides).lambda_replay == 1.0
    assert make_config(**M.get("derpp").overrides).der_beta == 0.5 and make_config(**M.get("der").overrides).der_beta == 0.0


# ----------------------------------------------------------------------------- verifier v2
def test_anchor_methods_exist_and_do_not_chain():
    for name, spec in M.METHODS.items():
        if spec.anchor:
            assert spec.anchor_method in M.METHODS, name
            assert not M.get(spec.anchor_method).anchor, f"{name}: the anchor {spec.anchor_method} is itself anchored"
        else:
            assert spec.anchor_method == "neax" and not spec.derive, name        # default untouched when unused
    kz_controls = [n for n, s in M.METHODS.items() if s.anchor and s.anchor_method == "neax_kz"]
    assert sorted(kz_controls) == ["kz_random_exact", "kz_static_final_channels", "kz_static_final_feat"]
    assert M.get("neax_random_exact").anchor_method == "neax" and M.get("static_final_feat").anchor_method == "neax"


def test_kz_methods_differ_from_neax_only_where_documented():
    base = M.get("neax_kz").overrides
    assert base["verifier_policy"] == "kappa_z" and base["probe_z"] > 0 and base["probe_max_steps"] > 40
    assert M.get("neax_kz_fixed").overrides == {**base, "probe_max_steps": 0}
    assert M.get("neax_kz_wide").overrides == {**base, "probe_recent_limit": 1024, "probe_replay_limit": 1000}
    assert M.get("neax_kz_fixed").follows == M.get("neax_kz_wide").follows == "neax_kz"
    assert M.get("kz_static_final_channels").follows == "replay" == M.get("kz_static_final_feat").follows
    # the matched controls use the same derivation as their NEAX counterparts, only from another anchor
    for kz, old in (("kz_random_exact", "neax_random_exact"), ("kz_static_final_channels", "static_final_channels"),
                    ("kz_static_final_feat", "static_final_feat")):
        assert M.get(kz).derive == M.get(old).derive and M.get(kz).overrides == M.get(old).overrides


def test_kz_controls_are_derived_from_the_kz_run():
    summ = {"params_final": 38_000, "n_expansions": 3, "n_proposals": 8, "n_policy_accepted": 3}
    assert M.derive_overrides(M.get("kz_random_exact"), "cnn", 100, CIFAR, 0.5, 128, summ) == \
        {"random_n_accept": 3, "random_n_proposals": 8}
    ov = M.derive_overrides(M.get("kz_static_final_feat"), "cnn", 100, CIFAR, 0.5, 128, summ)
    assert abs(arch.cnn_params(ov["channels"], ov["feat"], 100) - 38_000) / 38_000 < 0.005
