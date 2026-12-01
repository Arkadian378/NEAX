from neax import protocol as P
from neax import resolve as R
from neax.results import parse_set_args

ANCHOR = {"params_final": 34_356 + 5 * 1_224, "n_expansions": 5, "n_proposals": 9, "n_policy_accepted": 6}


def test_precedence_and_budget():
    b = P.get_benchmark("cifar100_w050")
    cfg, count = R.resolve_config(b, "neax", 3)
    assert cfg.max_params == 80_000 and cfg.backbone_width_mult == 0.5 and cfg.seed == 3 and count is None
    # file "all" < method recipe < file "methods" < cli
    file_cfg = {"all": {"lambda_replay": 3.0}, "benchmarks": {}, "methods": {"replay": {"lambda_replay": 4.0}}}
    assert R.resolve_config(b, "neax", 0, file_cfg)[0].lambda_replay == 3.0
    assert R.resolve_config(b, "replay", 0, file_cfg)[0].lambda_replay == 4.0
    assert R.resolve_config(b, "replay_lam1", 0, file_cfg)[0].lambda_replay == 1.0     # recipe beats "all"
    assert R.resolve_config(b, "replay", 0, file_cfg, {"lambda_replay": 7.0})[0].lambda_replay == 7.0


def test_static_large_uses_large_width():
    b = P.get_benchmark("cifar100_w025")
    cfg, _ = R.resolve_config(b, "static_large", 0)
    assert cfg.backbone_width_mult == 1.0 and not cfg.enable_expansion
    cfg, _ = R.resolve_config(b, "replay", 0)
    assert cfg.backbone_width_mult == 0.25


def test_anchor_derived_configs():
    b = P.get_benchmark("cifar100_w050")
    cfg, _ = R.resolve_config(b, "static_final_channels", 0, anchor_summary=ANCHOR)
    assert cfg.channels is not None and cfg.feat is not None and not cfg.enable_expansion
    cfg, _ = R.resolve_config(b, "neax_random_exact", 0, anchor_summary=ANCHOR)
    assert (cfg.verifier_policy, cfg.random_n_accept, cfg.random_n_proposals) == ("random_exact", 5, 9)
    cfg, count = R.resolve_config(b, "scheduled_matched", 0, anchor_summary=ANCHOR)
    assert count == 5 and cfg.trigger == "schedule"
    cfg, count = R.resolve_config(b, "scheduled3", 0)
    assert count == 3 and cfg.block_variant == "zero_out" and cfg.growth_width == 8


def test_schedule_steps():
    b = P.get_benchmark("cifar100_w050")
    cfg, count = R.resolve_config(b, "scheduled3", 0)
    steps = R.schedule_steps("scheduled3", cfg, count, 3950, 0)
    assert steps == [1000, 2000, 3000]
    cfg, count = R.resolve_config(b, "random_matched", 4, anchor_summary=ANCHOR)
    a = R.schedule_steps("random_matched", cfg, count, 3950, 4)
    assert len(a) == 5 and a == R.schedule_steps("random_matched", cfg, count, 3950, 4)
    cfg, count = R.resolve_config(b, "replay", 0)
    assert R.schedule_steps("replay", cfg, count, 3950, 0) == []


def test_fingerprint_changes_with_config_and_anchor_but_not_device():
    b = P.get_benchmark("cifar100_w050")
    cfg, _ = R.resolve_config(b, "neax", 0, device="cpu")
    cfg_gpu, _ = R.resolve_config(b, "neax", 0, device="cuda")
    f0 = R.run_fingerprint(b, "neax", 0, cfg, [], None, None)
    assert f0 == R.run_fingerprint(b, "neax", 0, cfg_gpu, [], None, None)
    cfg2, _ = R.resolve_config(b, "neax", 0, cli_set={"probe_steps": 20})
    assert f0 != R.run_fingerprint(b, "neax", 0, cfg2, [], None, None)
    assert f0 != R.run_fingerprint(b, "neax", 0, cfg, [], None, "abc")
    assert f0 != R.run_fingerprint(b, "neax", 1, cfg, [], None, None)


def test_every_benchmark_method_pair_resolves():
    import itertools
    from neax import methods as M
    for key, name in itertools.product(P.BENCHMARKS, M.METHODS):
        b = P.get_benchmark(key)
        spec = M.get(name)
        anchor = ANCHOR if spec.anchor else None
        if spec.anchor and spec.derive.startswith("static_"):
            anchor = {**ANCHOR, "params_final": b.initial_params() + 3000}
        R.resolve_config(b, name, 0, anchor_summary=anchor)


def test_parse_set_args():
    assert parse_set_args(["a=1", "b=0.5", "c=zero_gate", "d=[1,2]", "e=true"]) == {
        "a": 1, "b": 0.5, "c": "zero_gate", "d": [1, 2], "e": True}


def test_results_computed_before_verifier_v2_keep_their_fingerprint():
    """The new options at their default must not enter the hash, otherwise every finished run would be redone."""
    import dataclasses
    from neax.config import FIELDS_ADDED_AFTER_2_0, NEAXConfig
    assert FIELDS_ADDED_AFTER_2_0[:2] == ("probe_z", "probe_max_steps")   # + the adaptive-horizon / id-dedup options
    b = P.get_benchmark("cifar100_w050")
    cfg, _ = R.resolve_config(b, "neax", 0, device="cpu")
    old_style = cfg.to_dict()
    old_style.pop("device")
    for k in FIELDS_ADDED_AFTER_2_0:
        old_style.pop(k)                                      # a result file written by the previous version
    payload = {"code": P.CODE_VERSION, "benchmark": b.key, "bench_def": b.__dict__ | {"cfg_overrides": list(b.cfg_overrides)},
               "method": "neax", "seed": 0, "config": old_style, "steps": [], "dev_fraction": None, "anchor": None,
               "extra": {}}
    assert R.run_fingerprint(b, "neax", 0, cfg, [], None, None) == P.fingerprint(payload)
    # ... while a non-default value of the new options does change it
    kz, _ = R.resolve_config(b, "neax", 0, cli_set={"verifier_policy": "kappa_z", "probe_z": 1.0}, device="cpu")
    assert R.run_fingerprint(b, "neax", 0, kz, [], None, None) != R.run_fingerprint(b, "neax", 0, cfg, [], None, None)
    assert dataclasses.replace(NEAXConfig(), **{}).probe_z == 0.0


def test_follows_inherits_the_tuned_section_of_the_method_a_variant_varies():
    b = P.get_benchmark("cifar100_w050")
    fc = {"all": {"growth_width": 16},
          "methods": {"neax_kz": {"probe_z": 2.0, "probe_min_gain": 0.005}, "replay": {"lambda_replay": 1.0}}}
    c, _ = R.resolve_config(b, "neax_kz", 0, fc)
    assert (c.probe_z, c.probe_min_gain, c.probe_max_steps, c.growth_width) == (2.0, 0.005, 160, 16)
    c, _ = R.resolve_config(b, "neax_kz_fixed", 0, fc)               # tuned (z, gain) follow, the horizon stays fixed
    assert (c.probe_z, c.probe_min_gain, c.probe_max_steps) == (2.0, 0.005, 0)
    c, _ = R.resolve_config(b, "neax_kz_wide", 0, fc)
    assert (c.probe_z, c.probe_max_steps, c.probe_recent_limit, c.probe_replay_limit) == (2.0, 160, 1024, 1000)
    a = {"params_final": 40_000, "n_expansions": 4, "n_proposals": 9, "n_policy_accepted": 4}
    c, _ = R.resolve_config(b, "kz_static_final_channels", 0, fc, anchor_summary=a)
    assert c.lambda_replay == 1.0 and not c.enable_expansion       # the tuned Replay weight
    c, _ = R.resolve_config(b, "kz_random_exact", 0, fc, anchor_summary=a)
    assert c.verifier_policy == "random_exact" and c.probe_z == 0.0 and (c.random_n_accept, c.random_n_proposals) == (4, 9)
    # an explicit section of the variant itself beats the inherited one
    fc2 = {"methods": {**fc["methods"], "neax_kz_wide": {"probe_z": 0.5}}}
    assert R.resolve_config(b, "neax_kz_wide", 0, fc2)[0].probe_z == 0.5
    # a legacy-equivalent selection (z = 0, fixed horizon) turns every variant into the paper's rule
    leg = {"methods": {"neax_kz": {"probe_z": 0.0, "probe_min_gain": -0.01, "probe_max_steps": 0}}}
    for m in ("neax_kz", "neax_kz_fixed", "neax_kz_wide"):
        c, _ = R.resolve_config(b, m, 0, leg)
        assert (c.probe_z, c.probe_min_gain, c.probe_max_steps) == (0.0, -0.01, 0), m
