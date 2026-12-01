"""Tuning logic (selection, candidate validation, tuned config) without torch."""
import json
import tempfile
from pathlib import Path

from neax import tuning as T
from neax.config import NEAXConfig
from neax.resolve import resolve_config
from neax.protocol import get_benchmark
from neax.results import atomic_json, load_config_file

ROOT = Path(__file__).resolve().parent.parent


def _res(method, seed, fin, auc, forget, params=34000, dev=0.1):
    return {"R": [[0.0]], "method": method, "seed": seed, "benchmark": T.TUNING_BENCHMARK,
            "metrics": {"final_accuracy": fin, "average_accuracy": auc, "forgetting": forget},
            "summary": {"params_final": params, "n_expansions": 0}, "protocol": {"dev_fraction": dev}}


def test_shipped_candidates_are_valid_and_cover_the_old_list():
    cands = T.load_neax_candidates(ROOT / "configs" / "neax_candidates.json")
    assert len(cands) == 18 and cands["default"] == {}
    g = T.grids(cands)
    assert {k: len(v) for k, v in g.items()} == {"replay": 4, "der": 4, "derpp": 6, "neax": 18, "kz": 10, "adaptive": 9}
    assert T.DEFAULT_GROUPS == ("replay", "der", "derpp", "neax") and "kz" in T.GROUPS
    assert not any("J" == name[0] and name[1:3].isdigit() for name in cands)        # no development codes left


def test_candidate_validation_rejects_protocol_and_unknown_keys():
    with tempfile.TemporaryDirectory() as d:
        bad = Path(d) / "c.json"
        bad.write_text(json.dumps({"candidates": {"default": {}, "x": {"memory_size": 500}}}), encoding="utf-8")
        try:
            T.load_neax_candidates(bad)
            raise AssertionError("memory_size must be refused")
        except ValueError as e:
            assert "protocol" in str(e)
        bad.write_text(json.dumps({"candidates": {"default": {}, "x": {"nonsense": 1}}}), encoding="utf-8")
        try:
            T.load_neax_candidates(bad)
            raise AssertionError("unknown option must be refused")
        except ValueError as e:
            assert "unknown" in str(e)
        bad.write_text(json.dumps({"candidates": {"x": {}}}), encoding="utf-8")
        try:
            T.load_neax_candidates(bad)
            raise AssertionError("missing default must be refused")
        except ValueError:
            pass


def test_utility_formula():
    s = T.utility({"final_accuracy": 0.2, "average_accuracy": 0.3, "forgetting": 0.1}, {"params_final": 15000}, 30000)
    assert abs(s - (0.5 * 20 + 0.5 * 30 - 0.2 * 10 - 0.05)) < 1e-9


def test_collect_refuses_test_split_results():
    with tempfile.TemporaryDirectory() as d:
        atomic_json(Path(d) / "lambda1.0" / T.TUNING_BENCHMARK / "replay_seed30.json", _res("replay", 30, .1, .2, .1, dev=None))
        try:
            T.collect(d, "replay", ["lambda1.0"], (30,))
            raise AssertionError("results that are not dev-split must be refused")
        except ValueError as e:
            assert "development split" in str(e)


def test_selection_and_tuned_config_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        grids = T.baseline_grids()["replay"]
        scores = {"lambda0.5": .20, "lambda1.0": .22, "lambda2.0": .21, "lambda4.0": .25}      # 4.0 wins
        for name, a in scores.items():
            for s in (30, 31, 32):
                atomic_json(d / name / T.TUNING_BENCHMARK / f"replay_seed{s}.json", _res("replay", s, a, a, 0.1))
        res = T.collect(d, "replay", list(grids), (30, 31, 32))
        assert T.missing(res, (30, 31, 32)) == []
        lb = T.leaderboard(res, 30000, "lambda0.5")
        assert lb.iloc[0]["candidate"] == "lambda4.0" and lb.iloc[0]["seed_wins_vs_lambda0.5"] == 3
        cfg = T.tuned_config({"replay": grids["lambda4.0"], "neax": {"growth_width": 16}}, "n")
        assert cfg["all"] == {"growth_width": 16}
        assert cfg["methods"]["replay"] == {"lambda_replay": 4.0}
        assert cfg["methods"]["static_final_channels"] == {"lambda_replay": 4.0}          # Replay family follows Replay
        # the written file is accepted by the loader and changes exactly the intended runs
        p = d / "tuned.json"
        atomic_json(p, cfg)
        fc = load_config_file(str(p))
        bench = get_benchmark(T.TUNING_BENCHMARK)
        c_neax, _ = resolve_config(bench, "neax", 0, fc, {}, "cpu", None)
        c_rep, _ = resolve_config(bench, "replay", 0, fc, {}, "cpu", None)
        assert c_neax.growth_width == 16 and c_neax.lambda_replay == NEAXConfig().lambda_replay
        assert c_rep.lambda_replay == 4.0 and c_rep.growth_width == 16


def test_missing_runs_are_reported():
    with tempfile.TemporaryDirectory() as d:
        atomic_json(Path(d) / "a" / T.TUNING_BENCHMARK / "der_seed30.json", _res("der", 30, .1, .1, .1))
        res = T.collect(d, "der", ["a"], (30, 31))
        assert T.missing(res, (30, 31)) == ["a/seed31"]


def test_default_json_is_identical_to_the_code_defaults():
    from neax.protocol import get_benchmark as gb
    fc = load_config_file(str(ROOT / "configs" / "default.json"))
    for key in ("cifar100_w050", "pmnist_mlp", "core50_w050"):
        for method in ("neax", "replay", "derpp"):
            a, _ = resolve_config(gb(key), method, 0, None, {}, "cpu", None)
            b, _ = resolve_config(gb(key), method, 0, fc, {}, "cpu", None)
            assert a.to_dict() == b.to_dict(), (key, method)


# ----------------------------------------------------------------------------- verifier v2 (group kz)
def test_kz_grid_starts_with_the_paper_rule_and_every_candidate_is_a_valid_config():
    g = T.kz_grid()
    first = next(iter(g))
    assert first == T.KZ_LEGACY and g[first] == {"probe_z": 0.0, "probe_min_gain": -0.01, "probe_max_steps": 0}
    assert len(g) == 10 and T.method_of("kz") == "neax_kz"
    bench = get_benchmark(T.TUNING_BENCHMARK)
    ref, _ = resolve_config(bench, "neax", 0, None, {}, "cpu", None)
    for name, ov in g.items():
        cfg, _ = resolve_config(bench, "neax_kz", 0, T.config_file_for("kz", ov, {"growth_width": 16}), {}, "cpu", None)
        assert cfg.verifier_policy == "kappa_z" and cfg.growth_width == 16, name          # the NEAX recipe is inherited
        for k, v in ov.items():
            assert getattr(cfg, k) == v, (name, k)
    # legacy-equivalent really is the paper's configuration written as kappa_z
    leg, _ = resolve_config(bench, "neax_kz", 0, T.config_file_for("kz", g[first]), {}, "cpu", None)
    assert (leg.probe_z, leg.probe_min_gain, leg.probe_max_steps) == (0.0, ref.probe_min_gain, 0)
    assert T.config_file_for("kz", {"probe_z": 1.0}) == {"all": {}, "methods": {"neax_kz": {"probe_z": 1.0}}}
    assert T.config_file_for("neax", {"growth_width": 16}) == {"all": {"growth_width": 16}}      # unchanged


def test_kz_selection_goes_to_the_kz_method_and_is_merged_into_an_existing_file():
    old = T.tuned_config({"replay": {"lambda_replay": 1.0}, "der": {"der_alpha": 0.3}, "neax": {"growth_width": 32}}, "old")
    new = T.merge_tuned(old, {"kz": {"probe_z": 2.0, "probe_min_gain": 0.005}}, "kz")
    assert new["all"] == {"growth_width": 32}                                     # the NEAX recipe survives
    assert new["methods"]["neax_kz"] == {"probe_z": 2.0, "probe_min_gain": 0.005}
    for m in T.REPLAY_FAMILY:
        assert new["methods"][m] == {"lambda_replay": 1.0}, m
    assert new["methods"]["der"] == {"der_alpha": 0.3} and new["note"] == "kz"
    assert old["methods"].get("neax_kz") is None                                  # the input is not modified
    # a re-tuned group REPLACES its previous entries instead of accumulating stale options
    again = T.merge_tuned(new, {"kz": {"probe_z": 1.0, "probe_min_gain": 0.0}})
    assert again["methods"]["neax_kz"] == {"probe_z": 1.0, "probe_min_gain": 0.0}
    again = T.merge_tuned(new, {"neax": {}})                                      # NEAX re-tuned to the defaults
    assert "all" not in again and again["methods"]["neax_kz"] == new["methods"]["neax_kz"]
    again = T.merge_tuned(new, {"replay": {"lambda_replay": 4.0}})
    assert again["methods"]["replay"] == {"lambda_replay": 4.0} and again["all"] == {"growth_width": 32}
    assert T.merge_tuned(None, {"kz": {"probe_z": 1.0}})["methods"] == {"neax_kz": {"probe_z": 1.0}}
    # the file is accepted by the loader and drives the three kz variants and the Replay-weighted controls
    bench = get_benchmark(T.TUNING_BENCHMARK)
    c, _ = resolve_config(bench, "neax_kz_wide", 0, new, {}, "cpu", None)
    assert (c.probe_z, c.probe_min_gain, c.growth_width, c.probe_recent_limit) == (2.0, 0.005, 32, 1024)


def _kz_dev_results(root, scores, seeds=(30, 31, 32)):
    for name, a in scores.items():
        for s in seeds:
            atomic_json(root / "kz" / name / T.TUNING_BENCHMARK / f"neax_kz_seed{s}.json",
                        _res("neax_kz", s, a, a, 0.1))


def test_tune_cli_selects_kz_and_merges_into_tuned_json_without_running_anything():
    import tune
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        tuned = d / "tuned.json"
        atomic_json(tuned, T.tuned_config({"replay": {"lambda_replay": 1.0}, "neax": {"growth_width": 16}}, "first"))
        grid = T.kz_grid()
        scores = {name: 0.20 for name in grid}
        scores["z1.0_gain0.005"] = 0.30                                              # clear winner
        _kz_dev_results(d, scores)
        rc = tune.main(["--groups", "kz", "--select-only", "--out", str(d), "--write", str(tuned),
                        "--recipe", str(tuned), "--seeds", "30", "31", "32"])
        assert rc == 0
        merged = load_config_file(str(tuned))
        assert merged["all"] == {"growth_width": 16} and merged["methods"]["replay"] == {"lambda_replay": 1.0}
        assert merged["methods"]["neax_kz"] == {"probe_z": 1.0, "probe_min_gain": 0.005}
        report = json.loads((d / "tuned_report.json").read_text(encoding="utf-8"))
        assert report["kz"]["selected"] == "z1.0_gain0.005" and report["kz"]["neax_recipe"] == {"growth_width": 16}
        lb = report["kz"]["leaderboard"]
        assert lb[0]["candidate"] == "z1.0_gain0.005" and "delta_vs_" + T.KZ_LEGACY in lb[0]


def test_tune_cli_refuses_kz_together_with_neax_and_seeds_of_the_reporting_set():
    import tune
    for argv in (["--groups", "kz", "neax", "--dry-run"], ["--groups", "kz", "--seeds", "3", "--dry-run"]):
        try:
            tune.main(argv)
        except SystemExit as e:
            assert e.code == 2
        else:
            raise AssertionError(argv)
