"""Analysis layer on synthetic result files (no torch): known effects must be recovered."""
import json
import math
import tempfile
from pathlib import Path

import numpy as np

from neax import analysis as A
from neax.results import atomic_json


def _result(bench, method, seed, acc, final, forget, params=40000, expansions=0, probes=None, proposals=0, accepted=0):
    T = 3
    R = [[acc if j <= i else 0.0 for j in range(T)] for i in range(T)]
    return {
        "schema": 2, "benchmark": bench, "method": method, "seed": seed, "R": R,
        "metrics": {"average_accuracy": acc, "final_accuracy": final, "forgetting": forget, "bwt": -forget},
        "summary": {"params_final": params, "params_initial": 34000, "params_stepweighted_mean": params - 1000.0, "n_expansions": expansions,
                    "n_proposals": proposals, "n_policy_accepted": accepted, "n_budget_rejected": 0,
                    "total_compute_gradient_updates": 1000, "flops_final": 1e6},
        "protocol": {"dev_fraction": None, "debug": False}, "probes": probes or [], "events": [], "log": [],
        "wall_seconds": 1.0,
    }


def _fixture(root: Path, n_seeds=10):
    rng = np.random.default_rng(0)
    for s in range(n_seeds):
        base = 0.30 + 0.02 * rng.normal()                    # stream-level effect shared by all methods
        probes = [{"step": 1000 * k, "kappa": float(x), "kappa_se": 0.01, "accepted": bool(x > -0.01),
                   "policy": "kappa", "n_val_recent": 50, "n_val_replay": 50}
                  for k, x in enumerate(rng.normal(0.0, 0.01, size=5))]
        rows = {
            "neax": (base + 0.010, 0.25, 0.10, 41000, 3, probes, 6, 3),
            "replay": (base, 0.24, 0.12, 34000, 0, None, 0, 0),
            "static_final_channels": (base + 0.010 + 0.001 * rng.normal(), 0.25, 0.10, 41000, 0, None, 0, 0),
            "static_final_uniform": (base - 0.020, 0.22, 0.14, 41000, 0, None, 0, 0),
            "neax_random_exact": (base + 0.002, 0.24, 0.11, 41000, 3, None, 0, 0),
        }
        for m, (a, f, g, p, e, pr, npro, nacc) in rows.items():
            atomic_json(root / "bench_a" / f"{m}_seed{s}.json",
                        _result("bench_a", m, s, a, f, g, p, e, pr, npro, nacc))


def test_load_and_summarize():
    with tempfile.TemporaryDirectory() as d:
        _fixture(Path(d))
        df = A.load_frame(d)
        assert len(df) == 50 and set(df["method"]) >= {"neax", "replay"}
        s = A.summarize(df)
        assert (s["n"] == 10).all()
        ne = s[s["method"] == "neax"].iloc[0]
        assert 25 < ne["A_mean"] < 40 and ne["params"] == 41000
        tab = A.main_table(df)
        assert "±" in tab.iloc[0]["Avg. acc. (%)"]
        assert "Params (mean over stream)" in tab.columns and tab.iloc[0]["Params (mean over stream)"] in ("40,000", "33,000")
        md = A.to_markdown(tab)
        assert md.count("\n") == len(tab) + 1


def test_paired_recovers_known_effects():
    with tempfile.TemporaryDirectory() as d:
        _fixture(Path(d))
        df = A.best_static(A.load_frame(d))
        pt = A.paired_table(df, "neax", "average_accuracy")
        by = pt.set_index("method")
        # neax vs replay: +1.0 pp every seed -> significant, paired removes the stream variance
        assert abs(by.loc["replay", "diff"] - 1.0) < 1e-9
        assert by.loc["replay", "verdict"] == "ref better"
        assert by.loc["replay", "wins"] == 10
        # neax vs uniform static: +3 pp
        assert abs(by.loc["static_final_uniform", "diff"] - 3.0) < 1e-9
        # neax vs the best static allocation (channels): indistinguishable
        assert by.loc["static_final_best", "verdict"] == "inconclusive"
        assert abs(by.loc["static_final_best", "diff"]) < 0.2
        # Holm never decreases a p value
        assert (pt["p_perm_holm"] >= pt["p_perm"] - 1e-12).all()


def test_verdict_forgetting_direction():
    row = {"p_perm_holm": 0.01, "ci_lo": -3.0, "ci_hi": -1.0, "diff": -2.0}
    assert A.verdict(row, "forgetting") == "ref better"          # lower forgetting is better
    assert A.verdict(row, "average_accuracy") == "ref worse"
    assert A.verdict({**row, "p_perm_holm": 0.2}, "forgetting") == "inconclusive"
    assert A.verdict({**row, "ci_hi": 0.5}, "forgetting") == "inconclusive"
    assert A.verdict({**row, "p_perm_holm": float("nan")}, "forgetting") == "inconclusive"


def test_nulls_in_result_files_do_not_break_loading():
    with tempfile.TemporaryDirectory() as d:
        r = _result("b", "neax", 0, 0.3, 0.25, 0.1)
        r["metrics"]["bwt"] = None                                # NaN is stored as null
        r["summary"]["n_budget_rejected"] = None
        atomic_json(Path(d) / "b" / "neax_seed0.json", r)
        df = A.load_frame(d)
        assert len(df) == 1 and math.isnan(df.iloc[0]["bwt"])


def test_kappa_summary():
    with tempfile.TemporaryDirectory() as d:
        _fixture(Path(d))
        pf = A.probe_frame(d)
        assert len(pf) == 50 and set(pf["method"]) == {"neax"}
        ks = A.kappa_summary(pf, "neax").iloc[0]
        assert ks["probes"] == 50
        # kappa ~ N(0, 0.01) and SE = 0.01 -> almost every probe is within 2 SE of zero
        assert ks["|kappa|<2se_%"] > 85
        assert ks["acc@-0.01_%"] > ks["acc@+0.05_%"]             # stricter threshold accepts less


def test_control_table_and_report_files():
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as out:
        _fixture(Path(d))
        df = A.load_frame(d)
        ct = A.control_table(df)
        assert {"exp_control", "exp_ref"} <= set(ct.columns)
        files = A.write_report(df, A.probe_frame(d), out, ["e1_static", "e2_verifier"], plots=False)
        names = {f.name for f in files}
        assert "report.md" in names and "e1_static_paired_average_accuracy.csv" in names
        text = (Path(out) / "report.md").read_text(encoding="utf-8")
        assert "(1) NEAX vs static networks" in text and "Verifier diagnostics" in text
        assert "inconclusive" in text and "static_final_best" in text


def test_dev_runs_are_flagged():
    with tempfile.TemporaryDirectory() as d:
        r = _result("b", "neax", 0, 0.3, 0.25, 0.1)
        r["protocol"]["dev_fraction"] = 0.1
        atomic_json(Path(d) / "b" / "neax_seed0.json", r)
        assert A.load_frame(d).iloc[0]["dev"]


def test_plots_are_written():
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as out:
        _fixture(Path(d))
        df = A.load_frame(d)
        files = A.write_report(df, A.probe_frame(d), out, ["e1_static"], plots=True)
        names = {f.name for f in files}
        assert "e1_static_forest.png" in names and "pareto_bench_a.png" in names
        assert (Path(out) / "pareto_bench_a.png").stat().st_size > 1000


# ----------------------------------------------------------------------------- verifier v2 reports
def _kz_fixture(root: Path, n_seeds=6):
    rng = np.random.default_rng(1)
    for s in range(n_seeds):
        base = 0.30 + 0.02 * rng.normal()
        probes = [{"step": 1000 * k, "kappa": 0.02, "kappa_se": 0.01, "accepted": bool(k % 2), "policy": "kappa_z",
                   "steps": 40 if k % 2 else 160, "n_val_recent": 400, "n_val_replay": 400} for k in range(4)]
        rows = {   # method: (avg, params, expansions, compute, probes)
            "replay": (base, 34000, 0, 1_000_000, None),
            "neax": (base + 0.010, 41000, 5, 1_100_000, None),
            "neax_kz": (base + 0.010, 37000, 2, 1_150_000, probes),
            "kz_random_exact": (base + 0.004, 37000, 2, 1_080_000, None),
            "kz_static_final_channels": (base + 0.009, 37000, 0, 1_000_000, None),
        }
        for m, (a, par, e, comp, pr) in rows.items():
            r = _result("bench_a", m, s, a, 0.25, 0.1, par, e, pr)
            r["summary"]["total_compute_gradient_updates"] = comp
            if pr:
                r["summary"]["probe_sample_gradients"] = 2_000_000
            atomic_json(root / "bench_a" / f"{m}_seed{s}.json", r)


def test_e6_report_uses_neax_kz_as_reference_and_reports_compute():
    ref, others, title = A.REPORTS["e6_verifier2"]
    assert ref == "neax_kz" and "neax" in others and "kz_random_exact" in others and "replay" in others
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as out:
        _kz_fixture(Path(d))
        df = A.load_frame(d)
        ct = A.compute_table(df, ["replay", "neax", "neax_kz"])
        row = ct[ct["method"] == "neax_kz"].iloc[0]
        assert abs(row["updates_M"] - 1.15) < 1e-9 and abs(row["x_replay"] - 1.15) < 1e-9 and row["params"] == 37000
        assert abs(row["probe_samples_M"] - 2.0) < 1e-9 and math.isnan(ct[ct["method"] == "neax"].iloc[0]["probe_samples_M"])
        assert ct[ct["method"] == "replay"].iloc[0]["x_replay"] == 1.0
        files = A.write_report(df, A.probe_frame(d), out, ["e6_verifier2"], plots=False)
        names = {f.name for f in files}
        assert "e6_verifier2_paired_average_accuracy.csv" in names and "e6_verifier2_compute.csv" in names
        assert "verifier_kappa_neax_kz.csv" in names
        text = (Path(out) / "report.md").read_text(encoding="utf-8")
        assert "Evidence-based verifier" in text and "verifier branches included" in text
        assert "kappa of the 'neax_kz' runs" in text and "probe_steps_mean" in text


def test_kappa_summary_reports_the_mean_probe_horizon_only_when_it_was_recorded():
    with tempfile.TemporaryDirectory() as d:
        _kz_fixture(Path(d))
        ks = A.kappa_summary(A.probe_frame(d), "neax_kz").iloc[0]
        assert abs(ks["probe_steps_mean"] - 100.0) < 1e-9 and abs(ks["accepted_%"] - 50.0) < 1e-9
    with tempfile.TemporaryDirectory() as d:
        _fixture(Path(d))                                             # probes without 'steps': legacy columns only
        assert "probe_steps_mean" not in A.kappa_summary(A.probe_frame(d), "neax").columns
