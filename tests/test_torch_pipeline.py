"""Memory, probe, trainers and the full runner on synthetic data (needs PyTorch; ~1-2 minutes on CPU)."""
import copy
from dataclasses import replace

import numpy as np
import torch

from neax import methods as M
from neax.acceptance import probe_checkpoints
from neax import protocol as P
from neax import resolve as RS
from neax.blocks import make_block
from neax.data import build_data
from neax.memory import ReservoirMemory
from neax.model import build_model
from neax.runner import online_steps, run_one
from neax.utils import isolated_rng_state
from neax.verifier import counterfactual_probe, probe_pools

BENCH = P.get_benchmark("synthetic")


def _data(seed=0):
    return build_data(BENCH, seed, "data")


def _run(method, seed=0, anchor=None, cli=None):
    data = _data(seed)
    cfg, count = RS.resolve_config(BENCH, method, seed, None, cli or {}, "cpu", anchor["summary"] if anchor else None)
    steps = RS.schedule_steps(method, cfg, count, online_steps(BENCH, data), seed)
    return run_one(BENCH, method, seed, cfg, data, steps, verbose=False)


# ---------------------------------------------------------------------------------- memory / rng
def test_isolated_rng_restores_every_stream():
    import random
    torch.manual_seed(1)
    np.random.seed(1)
    random.seed(1)
    ref = (torch.rand(3), np.random.rand(3), random.random())
    torch.manual_seed(1)
    np.random.seed(1)
    random.seed(1)
    with isolated_rng_state():
        torch.rand(100), np.random.rand(100), random.random()
    again = (torch.rand(3), np.random.rand(3), random.random())
    assert torch.equal(ref[0], again[0]) and np.array_equal(ref[1], again[1]) and ref[2] == again[2]


def test_reservoir_is_approximately_uniform_and_probe_set_keeps_the_rng():
    mem = ReservoirMemory(100, seed=0)
    ids = torch.arange(10_000).float().view(-1, 1)
    for i in range(0, 10_000, 50):
        mem.update(ids[i:i + 50], torch.zeros(50, dtype=torch.long))
    kept = mem.get_all()[0].squeeze(1)
    assert len(mem) == 100 and 3500 < kept.mean().item() < 6500
    state = mem._rng.getstate()
    mem.get_probe_set(32)
    assert mem._rng.getstate() == state


# ------------------------------------------------------------------------------------- probe
def _model_and_cfg(seed=0):
    torch.manual_seed(seed)
    cfg, _ = RS.resolve_config(BENCH, "neax", seed, None, {}, "cpu", None)
    return build_model(cfg, BENCH.input_shape, BENCH.n_classes), cfg


def test_probe_with_zero_updates_has_exactly_zero_effect_and_does_not_touch_the_model():
    model, cfg = _model_and_cfg()
    cfg = replace(cfg, probe_steps=0)            # bypass validate(): zero updates is a test-only setting
    x, y = torch.randn(80, *BENCH.input_shape), torch.randint(0, 6, (80,))
    before = copy.deepcopy(model.state_dict())
    blk = make_block("zero_out", model.feat_dim, cfg.growth_width, cfg.block_dropout)
    out = counterfactual_probe(model, blk, x[:40], y[:40], x[40:], y[40:], cfg, seed=3)
    assert abs(out["kappa"]) < 1e-5 and abs(out["loss_fix_recent"] - out["loss_grow_recent"]) < 1e-5
    assert len(model.blocks) == 0
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k]), k


def test_probe_is_observational_for_the_rng_streams():
    model, cfg = _model_and_cfg()
    x, y = torch.randn(80, *BENCH.input_shape), torch.randint(0, 6, (80,))
    blk = make_block("zero_out", model.feat_dim, cfg.growth_width, cfg.block_dropout)
    torch.manual_seed(5)
    a = torch.rand(4)
    torch.manual_seed(5)
    with isolated_rng_state():
        counterfactual_probe(model, blk, x[:40], y[:40], x[40:], y[40:], cfg, seed=3)
    assert torch.equal(torch.rand(4), a)


def test_probe_pools_remove_recent_samples_from_the_replay_pool():
    model, cfg = _model_and_cfg()
    mem = ReservoirMemory(200, seed=0)
    recent = []
    for _ in range(5):
        x, y = torch.randn(16, *BENCH.input_shape), torch.randint(0, 6, (16,))
        mem.update(x, y)
        recent.append((x, y))
    rx, ry, ox, oy, removed = probe_pools(recent, mem, cfg.with_(probe_dedup_sources=True), t=7)
    assert removed > 0
    for row in ox:
        assert not any(torch.equal(row, r) for r in rx)
    _, _, ox2, _, removed2 = probe_pools(recent, mem, cfg.with_(probe_dedup_sources=False), t=7)
    assert removed2 == 0 and len(ox2) > len(ox)


# ---------------------------------------------------------------------------------- full runs
def _check_schema(res):
    for k in ("R", "metrics", "summary", "events", "probes", "log", "config", "protocol", "experiences"):
        assert k in res, k
    assert np.array(res["R"]).shape == (3, 3)
    assert 0.0 <= res["metrics"]["average_accuracy"] <= 1.0
    assert res["summary"]["params_final"] >= res["summary"]["params_initial"]


def test_every_method_of_the_smoke_experiment_runs_end_to_end():
    anchors = {}                                          # 'neax' and 'neax_kz' anchor their own controls
    for name in P.order_methods(P.get_experiment("smoke").methods):
        spec = M.get(name)
        anchor = anchors.get(spec.anchor_method) if spec.anchor else None
        res = _run(name, anchor=anchor)
        _check_schema(res)
        if P.is_anchor_method(name):
            anchors[name] = res
        if name in ("neax", "neax_kz"):
            continue
        if spec.derive == "count":                       # calendar controls realise NEAX's number of expansions
            assert res["summary"]["n_expansions"] == anchor["summary"]["n_expansions"], name
        if spec.derive == "random_exact":                # never more; fewer only if the detector proposes less often
            assert res["summary"]["n_expansions"] <= anchor["summary"]["n_expansions"], name
        if spec.derive.startswith("static_"):
            assert abs(res["summary"]["params_final"] - anchor["summary"]["params_final"]) \
                <= 0.01 * anchor["summary"]["params_final"], name


def test_same_seed_is_reproducible():
    a, b = _run("replay", 1), _run("replay", 1)
    assert a["R"] == b["R"]
    c, d = _run("neax", 1), _run("neax", 1)
    assert c["R"] == d["R"] and c["summary"]["params_final"] == d["summary"]["params_final"]


def test_running_and_ignoring_the_verifier_does_not_change_the_trajectory():
    """probe_always_run executes the probe but the 'always' policy ignores it: bit-identical to not probing."""
    plain = _run("neax_detector_only", 2)
    probed = _run("neax_detector_only", 2, cli={"probe_always_run": True})
    assert len(probed["probes"]) > 0 or plain["summary"]["n_proposals"] == 0
    assert plain["R"] == probed["R"]
    assert plain["summary"]["n_expansions"] == probed["summary"]["n_expansions"]


# ------------------------------------------------------------------ verifier v2 (sequential probe)
def _probe_inputs(seed=0):
    model, cfg = _model_and_cfg(seed)
    x, y = torch.randn(160, *BENCH.input_shape), torch.randint(0, 6, (160,))
    blk = make_block("zero_out", model.feat_dim, cfg.growth_width, cfg.block_dropout)
    return model, cfg, blk, x, y


def _probe(model, blk, x, y, cfg, **kw):
    return counterfactual_probe(model, blk, x[:80], y[:80], x[80:], y[80:], cfg, seed=3, **kw)


def test_sequential_probe_checkpoints_equal_fresh_probes_of_the_same_length():
    """Continuing the two branches and evaluating again is the same computation as a longer fixed probe."""
    model, cfg, blk, x, y = _probe_inputs()
    seq = replace(cfg, verifier_policy="kappa_z", probe_z=1.0, probe_steps=5, probe_max_steps=20)
    out = _probe(model, blk, x, y, seq)                       # no stop_fn: runs through every horizon
    assert out["horizons"] == [5, 10, 20] and out["steps"] == 20
    for i, h in enumerate(out["horizons"]):
        fresh = _probe(model, blk, x, y, replace(cfg, probe_steps=h))
        assert fresh["steps"] == h and "horizons" not in fresh        # the fixed-horizon result has the legacy keys
        for key, trace in (("kappa", "kappa_trace"), ("kappa_se", "se_trace"), ("kappa_replay", "kappa_replay_trace")):
            assert abs(fresh[key] - out[trace][i]) < 1e-6, (h, key)
    assert abs(out["kappa"] - out["kappa_trace"][-1]) < 1e-9          # the reported result is the last horizon run


def test_probe_stops_as_soon_as_the_policy_says_the_decision_is_determined():
    model, cfg, blk, x, y = _probe_inputs()
    seq = replace(cfg, verifier_policy="kappa_z", probe_steps=5, probe_max_steps=20)
    early = _probe(model, blk, x, y, seq, stop_fn=lambda o: True)
    assert early["steps"] == 5 and early["horizons"] == [5]
    seen = []

    def stop(o):
        seen.append(o["steps"])
        return o["steps"] >= 10
    mid = _probe(model, blk, x, y, seq, stop_fn=stop)
    assert mid["steps"] == 10 and seen == [5, 10]                       # never asked at the last horizon
    fixed = _probe(model, blk, x, y, replace(cfg, probe_steps=5), stop_fn=lambda o: False)
    assert fixed["steps"] == 5 and "horizons" not in fixed             # no extension configured: a single horizon


def test_sequential_probe_does_not_touch_the_deployed_model():
    model, cfg, blk, x, y = _probe_inputs()
    before = copy.deepcopy(model.state_dict())
    seq = replace(cfg, verifier_policy="kappa_z", probe_steps=5, probe_max_steps=20)
    _probe(model, blk, x, y, seq)
    assert len(model.blocks) == 0
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k]), k


def test_wide_probe_pools_hold_more_validation_samples():
    model, cfg = _model_and_cfg()
    mem = ReservoirMemory(1500, seed=0)
    recent = []
    for _ in range(20):
        x, y = torch.randn(64, *BENCH.input_shape), torch.randint(0, 6, (64,))
        mem.update(x, y)
        recent.append((x, y))
    base = replace(cfg, probe_dedup_sources=False)
    narrow = probe_pools(recent, mem, replace(base, probe_recent_limit=256, probe_replay_limit=256), t=7)
    wide = probe_pools(recent, mem, replace(base, probe_recent_limit=1024, probe_replay_limit=1000), t=7)
    assert (len(narrow[0]), len(narrow[2])) == (256, 256) and (len(wide[0]), len(wide[2])) == (1024, 1000)


def test_kappa_z_with_the_papers_parameters_reproduces_neax_exactly():
    a = _run("neax", 3)
    b = _run("neax_kz", 3, cli={"probe_z": 0.0, "probe_min_gain": -0.01, "probe_max_steps": 0})
    assert a["R"] == b["R"]
    for k in ("n_expansions", "params_final", "n_proposals", "n_policy_accepted", "probe_gradient_updates"):
        assert a["summary"][k] == b["summary"][k], k
    assert [p["kappa"] for p in a["probes"]] == [p["kappa"] for p in b["probes"]]
    assert [p["accepted"] for p in a["probes"]] == [p["accepted"] for p in b["probes"]]


def test_probe_compute_is_counted_for_the_steps_actually_run():
    res = _run("neax_kz", 4)
    allowed = set(probe_checkpoints(res["config"]["probe_steps"], res["config"]["probe_max_steps"]))
    assert all(int(p["steps"]) in allowed for p in res["probes"])
    assert res["summary"]["probe_gradient_updates"] == 2 * sum(int(p["steps"]) for p in res["probes"])
    assert res["summary"]["probe_sample_gradients"] == 2 * sum(
        int(p["steps"]) * (int(p["n_train_recent"]) + int(p["n_train_replay"])) for p in res["probes"])
    assert res["summary"]["total_compute_gradient_updates"] >= res["summary"]["probe_gradient_updates"]
    plain = _run("neax", 4)                                           # the fixed-horizon probe costs 2*r per proposal
    assert plain["summary"]["probe_gradient_updates"] == 2 * plain["config"]["probe_steps"] * len(plain["probes"])


# ------------------------------------------------------------------ adaptive-horizon verifier (kappa_adaptive)
def test_adaptive_probe_sees_the_trace_and_matches_fresh_probes():
    model, cfg, blk, x, y = _probe_inputs()
    ad = replace(cfg, verifier_policy="kappa_adaptive", probe_z=1.0, probe_steps=4, probe_horizon_step=3,
                 probe_max_steps=12)
    seen = []

    def stop(o):
        seen.append(list(o["kappa_trace"]))
        return False
    out = _probe(model, blk, x, y, ad, stop_fn=stop)
    assert out["horizons"] == [4, 7, 10, 12] and out["steps"] == 12
    assert [len(s) for s in seen] == [1, 2, 3]                     # the rule sees the trace so far
    assert len(out["loss_grow_trace"]) == 4 and out["max_steps"] == 12
    fresh = _probe(model, blk, x, y, replace(cfg, probe_steps=7))
    assert abs(fresh["kappa"] - out["kappa_trace"][1]) < 1e-6


def test_neax_adaptive_and_its_controls_run_end_to_end():
    a = _run("neax_adaptive", 3)
    assert a["summary"]["n_proposals"] >= 1
    for p in a["probes"]:
        assert p["policy"] == "kappa_adaptive"
        assert p["reason"] in ("accepted", "saturated_without_gain", "unresolved_at_cap", "old_retention")
        assert p["steps"] <= p["max_steps"]
    r = _run("adaptive_random_exact", 3, anchor=a)
    assert r["summary"]["n_expansions"] <= a["summary"]["n_expansions"]
    s = _run("adaptive_static_final_channels", 3, anchor=a)
    assert s["summary"]["n_expansions"] == 0


def test_dedup_by_id_removes_augmented_copies_of_recent_images():
    model, cfg = _model_and_cfg()
    mem = ReservoirMemory(500, seed=0)
    recent, rids = [], []
    for b in range(6):
        x, y = torch.randn(16, *BENCH.input_shape), torch.randint(0, 6, (16,))
        ids = torch.arange(b * 16, (b + 1) * 16)
        mem.update(x, y, ids=ids)
        if b >= 3:                                                  # "second epoch": same images, new augmentation
            x2 = x + 0.01
            mem.update(x2, y, ids=ids)
            recent.append((x2, y))
            rids.append(ids)
    c = replace(cfg, probe_dedup_sources=True, probe_recent_limit=48, probe_replay_limit=500)
    _, _, ox, _, rem_bytes = probe_pools(recent, mem, c, t=1)
    _, _, ox2, _, rem_ids = probe_pools(recent, mem, replace(c, probe_dedup_by_id=True), t=1, recent_ids=rids)
    assert rem_ids == rem_bytes + 48 and len(ox2) == len(ox) - 48   # the first-epoch copies are gone too


def test_dedup_by_id_leaves_the_training_trajectory_unchanged():
    a = _run("neax_detector_only", 2)
    b = _run("neax_detector_only", 2, cli={"probe_dedup_by_id": True})
    assert a["R"] == b["R"] and a["summary"]["params_final"] == b["summary"]["params_final"]
