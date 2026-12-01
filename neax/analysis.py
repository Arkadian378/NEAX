"""Tables, paired statistics and verifier diagnostics from result files (pandas/numpy, no torch).

Everything here reads ``<results>/<benchmark>/<method>_seed<k>.json`` and never re-runs anything.
Accuracies are stored as fractions in the result files and reported in percent (pp for differences).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from . import stats
from .protocol import BENCHMARKS
from .results import iter_results

ACC_METRICS = ("average_accuracy", "final_accuracy", "forgetting")
LABELS = {"average_accuracy": "Avg. acc. (%)", "final_accuracy": "Final acc. (%)", "forgetting": "Forgetting (pp)"}


# --------------------------------------------------------------------------------- loading
def _num(x) -> float:
    """Result files store NaN/inf as null; turn anything non-numeric back into NaN."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _pct(x) -> float:
    return 100.0 * _num(x)


def load_frame(root, benchmarks: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """One row per run."""
    rows = []
    for r in iter_results(root):
        if benchmarks and r["benchmark"] not in benchmarks:
            continue
        m, s = r["metrics"], r["summary"]
        n_prop = s.get("n_proposals") or 0
        n_acc = s.get("n_policy_accepted") or 0
        rows.append({
            "benchmark": r["benchmark"], "method": r["method"], "seed": int(r["seed"]),
            "average_accuracy": _pct(m.get("average_accuracy")), "final_accuracy": _pct(m.get("final_accuracy")),
            "forgetting": _pct(m.get("forgetting")), "bwt": _pct(m.get("bwt")),
            "params_final": s.get("params_final"), "params_initial": s.get("params_initial"),
            "params_mean": s.get("params_stepweighted_mean"), "flops_final": s.get("flops_final"),
            "n_expansions": s.get("n_expansions") or 0, "n_proposals": n_prop,
            "n_policy_accepted": n_acc,
            "accept_rate": (n_acc / n_prop) if n_prop else float("nan"),
            "n_budget_rejected": s.get("n_budget_rejected") or 0,
            "compute_updates": s.get("total_compute_gradient_updates") or s.get("online_updates"),
            "probe_samples": s.get("probe_sample_gradients"),
            "wall_seconds": r.get("wall_seconds"), "dev": bool((r.get("protocol") or {}).get("dev_fraction")),
            "debug": bool((r.get("protocol") or {}).get("debug")),
            # number of expansions the control was supposed to match (anchor run of the same seed), NaN otherwise
            "target_expansions": _num(((r.get("protocol") or {}).get("anchor_summary") or {}).get("n_expansions")),
        })
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["benchmark", "method", "seed"]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------------- tables
def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample SD over seeds for every (benchmark, method)."""
    g = df.groupby(["benchmark", "method"], sort=False)
    out = g.agg(n=("seed", "count"),
                A_mean=("average_accuracy", "mean"), A_sd=("average_accuracy", lambda x: x.std(ddof=1)),
                F_mean=("final_accuracy", "mean"), F_sd=("final_accuracy", lambda x: x.std(ddof=1)),
                Fg_mean=("forgetting", "mean"), Fg_sd=("forgetting", lambda x: x.std(ddof=1)),
                params=("params_final", "mean"), params_mean=("params_mean", "mean"),
                expansions=("n_expansions", "mean"),
                flops=("flops_final", "mean")).reset_index()
    return out


def _fmt(x, nd=2):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def to_markdown(df: pd.DataFrame, floatfmt: int = 2) -> str:
    """Small GitHub-markdown table writer (avoids the optional ``tabulate`` dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append(_fmt(float(v), floatfmt))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main_table(df: pd.DataFrame, methods: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Paper-style table: ``mean ± sd`` for accuracy, final accuracy, forgetting; mean params and expansions."""
    s = summarize(df)
    if methods:
        s = s[s["method"].isin(methods)]
    out = pd.DataFrame({
        "benchmark": s["benchmark"], "method": s["method"], "seeds": s["n"],
        "Avg. acc. (%)": [f"{_fmt(a)} ± {_fmt(sd)}" for a, sd in zip(s["A_mean"], s["A_sd"])],
        "Final acc. (%)": [f"{_fmt(a)} ± {_fmt(sd)}" for a, sd in zip(s["F_mean"], s["F_sd"])],
        "Forgetting (pp)": [f"{_fmt(a)} ± {_fmt(sd)}" for a, sd in zip(s["Fg_mean"], s["Fg_sd"])],
        "Params (final)": [f"{int(round(p)):,}" if not math.isnan(p) else "-" for p in s["params"]],
        "Params (mean over stream)": [f"{int(round(p)):,}" if not math.isnan(p) else "-" for p in s["params_mean"]],
        "Exp.": [_fmt(e, 1) for e in s["expansions"]],
    })
    return out.reset_index(drop=True)


# ------------------------------------------------------------------------------ paired stats
def paired_table(df: pd.DataFrame, reference: str = "neax", metric: str = "average_accuracy",
                 methods: Optional[Sequence[str]] = None, n_boot: int = 20000) -> pd.DataFrame:
    """Reference minus every other method, paired by seed, per benchmark.

    ``diff`` is in percentage points (positive: the reference is better for accuracy metrics, so for
    ``forgetting`` a negative value favours the reference). p values are Holm-adjusted *within each
    benchmark* over the compared methods (``p_perm_holm``: exact sign-flip test; ``p_t_holm``: paired t).
    """
    rows = []
    for bench, sub in df.groupby("benchmark", sort=False):
        piv = sub.pivot_table(index="seed", columns="method", values=metric)
        if reference not in piv.columns:
            continue
        others = [m for m in piv.columns if m != reference and (not methods or m in methods)]
        block = []
        for m in others:
            pair = piv[[reference, m]].dropna()
            if len(pair) < 2:
                continue
            s = stats.paired_summary(pair[reference].values, pair[m].values, n_boot=n_boot)
            block.append({"benchmark": bench, "reference": reference, "method": m, "n": int(s["n"]),
                          "diff": s["mean"], "sd_diff": s["sd"], "se": s["se"], "ci_lo": s["ci_lo"],
                          "ci_hi": s["ci_hi"], "dz": s["dz"], "wins": int(s["wins"]), "t": s["t"],
                          "p_t": s["p_t"], "p_wilcoxon": s["p_wilcoxon"], "p_perm": s["p_perm"],
                          "n_needed": s["n_needed"]})
        if block:
            for key in ("p_t", "p_perm"):
                adj = stats.holm([b[key] for b in block])
                for b, a in zip(block, adj):
                    b[key + "_holm"] = a
            sd_ref = float(piv[reference].std(ddof=1)) if piv[reference].notna().sum() > 1 else float("nan")
            for b in block:
                b["diff_over_sd_ref"] = b["diff"] / sd_ref if sd_ref and sd_ref > 0 else float("nan")
                b["verdict"] = verdict(b, metric)
            rows.extend(block)
    return pd.DataFrame(rows)


def verdict(row, metric: str = "average_accuracy", alpha: float = 0.05) -> str:
    """Plain-language reading of one paired comparison (reference minus method).

    'ref better' / 'ref worse' only if the Holm-adjusted exact sign-flip p value is below ``alpha`` AND the
    95% bootstrap interval excludes zero; everything else is 'inconclusive' (which is NOT 'equal').
    For forgetting a negative difference favours the reference.
    """
    p, lo, hi, d = row.get("p_perm_holm"), row.get("ci_lo"), row.get("ci_hi"), row.get("diff")
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in (p, lo, hi, d)):
        return "inconclusive"
    if p < alpha and (lo > 0 or hi < 0):
        good = d < 0 if metric == "forgetting" else d > 0
        return "ref better" if good else "ref worse"
    return "inconclusive"


def best_static(df: pd.DataFrame, prefix: str = "static_final_") -> pd.DataFrame:
    """For every benchmark, the best of the matched-size static networks by MEAN accuracy (reported as
    ``static_final_best``) so that NEAX can be compared with the strongest static allocation. The choice
    is made on the same seeds it is evaluated on, which favours the static baseline (conservative)."""
    out = []
    for bench, sub in df.groupby("benchmark", sort=False):
        cands = [m for m in sub["method"].unique() if m.startswith(prefix)]
        if not cands:
            continue
        means = {m: sub[sub["method"] == m]["average_accuracy"].mean() for m in cands}
        best = max(means, key=means.get)
        chosen = sub[sub["method"] == best].copy()
        chosen["method"] = prefix + "best"
        out.append(chosen)
    return pd.concat([df] + out, ignore_index=True) if out else df


# -------------------------------------------------------------------------- verifier diagnostics
def probe_frame(root, benchmarks: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """One row per kappa measurement of every run (method, seed, benchmark, step, kappa, SE, decision)."""
    rows = []
    for r in iter_results(root):
        if benchmarks and r["benchmark"] not in benchmarks:
            continue
        for p in r.get("probes", []):
            rows.append({"benchmark": r["benchmark"], "method": r["method"], "seed": r["seed"],
                         "step": p.get("step"), "kappa": p.get("kappa"), "kappa_se": p.get("kappa_se"),
                         "kappa_z": p.get("kappa_z"), "kappa_recent": p.get("kappa_recent"),
                         "kappa_replay": p.get("kappa_replay"), "accepted": p.get("accepted"),
                         "policy": p.get("policy"), "reason": p.get("reason"),
                         "n_val_recent": p.get("n_val_recent"), "n_val_replay": p.get("n_val_replay"),
                         "duplicates_removed": p.get("duplicates_removed"), "steps": p.get("steps")})
    return pd.DataFrame(rows)


def kappa_summary(pf: pd.DataFrame, method: str = "neax", thresholds: Sequence[float] = (-0.01, 0.0, 0.01, 0.02, 0.05)):
    """How informative is kappa? Per benchmark: number of probes, share accepted, mean/SD of kappa, median
    standard error, share of probes whose kappa is within 2 SE of zero (statistically indistinguishable
    from 'no effect'), and the acceptance rate the same probes would have under other thresholds."""
    sub = pf[pf["method"] == method].copy()
    for c in ("kappa", "kappa_se"):
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
    sub = sub.dropna(subset=["kappa"])
    rows = []
    for bench, g in sub.groupby("benchmark", sort=False):
        k, se = g["kappa"].values.astype(float), g["kappa_se"].values.astype(float)
        ok = ~np.isnan(se)
        row = {"benchmark": bench, "probes": len(g), "accepted_%": 100 * float(np.mean(g["accepted"].astype(bool))),
               "kappa_mean": float(k.mean()), "kappa_sd": float(k.std(ddof=1)) if len(k) > 1 else float("nan"),
               "se_median": float(np.median(se[ok])) if ok.any() else float("nan"),
               "|kappa|<2se_%": 100 * float(np.mean(np.abs(k[ok]) < 2 * se[ok])) if ok.any() else float("nan"),
               "kappa>0_%": 100 * float(np.mean(k > 0))}
        if "steps" in g and pd.to_numeric(g["steps"], errors="coerce").notna().any():
            row["probe_steps_mean"] = float(pd.to_numeric(g["steps"], errors="coerce").mean())   # < max for sequential
        for th in thresholds:
            row[f"acc@{th:+.2f}_%"] = 100 * float(np.mean(k > th))
        rows.append(row)
    return pd.DataFrame(rows)


def stop_reason_summary(pf: pd.DataFrame, method: str = "neax_adaptive") -> pd.DataFrame:
    """Sequential verifiers: why each probe stopped and how long it ran, per benchmark.

    ``accepted`` / ``saturated_without_gain`` / ``unresolved_at_cap`` / ``old_retention`` (kappa_adaptive) or
    ``accepted`` / ``insufficient_marginal_gain`` / ``old_retention`` (kappa_z), in % of the probes, with the mean
    number of probe updates per branch. A verifier that mostly stops at the cap spends compute without deciding.
    """
    sub = pf[pf["method"] == method].copy()
    if sub.empty:
        return pd.DataFrame()
    sub["steps"] = pd.to_numeric(sub["steps"], errors="coerce")
    rows = []
    for bench, g in sub.groupby("benchmark", sort=False):
        row = {"benchmark": bench, "probes": len(g), "steps_mean": float(g["steps"].mean()),
               "steps_max": float(g["steps"].max())}
        for reason, n in g["reason"].value_counts().items():
            row[f"{reason}_%"] = 100.0 * n / len(g)
        rows.append(row)
    return pd.DataFrame(rows).fillna(0.0)


def matching_table(df: pd.DataFrame, methods: Sequence[str]) -> pd.DataFrame:
    """Realised vs target number of expansions of the count-matched controls (random acceptance, random timing).

    ``random_exact`` accepts exactly n of the first N proposals of its OWN run; if that run makes fewer than N
    proposals (rejections and acceptances change the detector's cooldowns) it ends with fewer expansions than the
    anchor. ``short_seeds`` counts seeds below the target: when it is not 0 the control is smaller than the method it
    is compared with, which favours the method, and ``*_random_matched`` (exact count, random timing) is the cleaner
    comparison.
    """
    from .methods import METHODS
    counted = [m for m in methods if m in METHODS and METHODS[m].derive in ("count", "random_exact", "random_bernoulli")]
    sub = df[df["method"].isin(counted) & df["target_expansions"].notna()].copy()
    if sub.empty:
        return pd.DataFrame()
    sub["short"] = sub["n_expansions"] < sub["target_expansions"]
    g = sub.groupby(["benchmark", "method"], sort=False).agg(
        target=("target_expansions", "mean"), realised=("n_expansions", "mean"),
        short_seeds=("short", "sum"), seeds=("seed", "nunique")).reset_index()
    g["short_seeds"] = g["short_seeds"].astype(int)
    return g


def compute_table(df: pd.DataFrame, methods: Sequence[str], baseline: str = "replay") -> pd.DataFrame:
    """Gradient updates including the verifier's temporary branches, per method, relative to ``baseline``.

    A method that spends more updates than Replay (extra consolidation, probes) must be compared with that in mind;
    ``compute_updates`` is ``total_compute_gradient_updates`` of the run summary. It counts UPDATES: a probe update
    on wide validation pools processes more samples than one on the default pools, which ``probe_samples_M``
    (millions of sample-gradients of the verifier's two branches, ``probe_sample_gradients``) makes visible.
    """
    sub = df[df["method"].isin(methods)].copy()
    sub["compute_updates"] = pd.to_numeric(sub["compute_updates"], errors="coerce")
    sub["probe_samples"] = pd.to_numeric(sub["probe_samples"], errors="coerce") if "probe_samples" in sub else float("nan")
    g = sub.groupby(["benchmark", "method"], sort=False).agg(
        updates_M=("compute_updates", "mean"), probe_samples_M=("probe_samples", "mean"),
        params=("params_final", "mean"), expansions=("n_expansions", "mean"),
        proposals=("n_proposals", "mean")).reset_index()
    g["probe_samples_M"] = g["probe_samples_M"] / 1e6
    base = g[g["method"] == baseline].set_index("benchmark")["updates_M"]
    g["updates_M"] = g["updates_M"] / 1e6
    g["x_" + baseline] = [(u * 1e6) / base[b] if b in base.index and base[b] > 0 else float("nan")
                          for b, u in zip(g["benchmark"], g["updates_M"])]
    g["params"] = g["params"].round().astype("Int64")
    return g


def control_table(df: pd.DataFrame, reference: str = "neax",
                  controls: Sequence[str] = ("neax_detector_only", "neax_random_exact", "neax_random_bernoulli",
                                              "scheduled_matched", "random_matched", "headonly_matched", "replay"),
                  metric: str = "average_accuracy") -> pd.DataFrame:
    """Reference vs the controls of experiment E2, with realised number of expansions of each."""
    pt = paired_table(df, reference, metric, methods=controls)
    if pt.empty:
        return pt
    exp = df.groupby(["benchmark", "method"])["n_expansions"].mean().rename("exp_control").reset_index()
    exp_ref = df[df["method"] == reference].groupby("benchmark")["n_expansions"].mean().rename("exp_ref").reset_index()
    pt = pt.merge(exp, on=["benchmark", "method"], how="left").merge(exp_ref, on="benchmark", how="left")
    return pt


# --------------------------------------------------------------------------------------- plots
def forest_plot(pt: pd.DataFrame, path, title: str = "", xlabel: str = "Paired difference in average accuracy (pp)"):
    """Mean paired difference with 95% bootstrap CI, one row per (benchmark, method)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if pt.empty:
        return
    pt = pt.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(pt) + 1.5))
    y = np.arange(len(pt))[::-1]
    ax.errorbar(pt["diff"], y, xerr=[pt["diff"] - pt["ci_lo"], pt["ci_hi"] - pt["diff"]], fmt="o", capsize=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{b} | {m}" for b, m in zip(pt["benchmark"], pt["method"])], fontsize=7)
    ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def pareto_plot(df: pd.DataFrame, path, benchmark: str):
    """Average accuracy vs final parameter count of every method on one benchmark."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = summarize(df[df["benchmark"] == benchmark])
    if s.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for _, r in s.iterrows():
        ax.errorbar(r["params"], r["A_mean"], yerr=r["A_sd"], fmt="o", capsize=2)
        ax.annotate(r["method"], (r["params"], r["A_mean"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("final parameters")
    ax.set_ylabel("average accuracy (%)")
    ax.set_title(BENCHMARKS[benchmark].label if benchmark in BENCHMARKS else benchmark, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------------------------ LaTeX
def to_latex(df: pd.DataFrame, caption: str = "", label: str = "") -> str:
    """Plain booktabs table of a (string-valued) frame."""
    cols = list(df.columns)
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("±", r"$\pm$")
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{" + "l" * 2 + "r" * (len(cols) - 2) + "}", r"\toprule",
             " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    last = None
    for _, row in df.iterrows():
        if last is not None and row[cols[0]] != last:
            lines.append(r"\midrule")
        last = row[cols[0]]
        lines.append(" & ".join(esc(row[c]) for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if caption:
        lines.append(rf"\caption{{{caption}}}")
    if label:
        lines.append(rf"\label{{{label}}}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- experiment reports
STATIC_ALLOCATIONS = ("static_final_uniform", "static_final_channels", "static_final_feat")
COMPUTE_REPORTS = ("e2_verifier", "e6_verifier2", "e7_adaptive")          # experiments whose methods differ in verifier compute

REPORTS = {
    # name: (reference, comparison methods, title)
    "e1_static": ("neax", STATIC_ALLOCATIONS + ("static_final_best", "static_large", "replay"),
                  "(1) NEAX vs static networks of NEAX's final size"),
    "e2_verifier": ("neax", ("neax_detector_only", "neax_random_exact", "neax_random_bernoulli", "scheduled_matched",
                             "random_matched", "headonly_matched", "neax_gain0", "neax_gain_pos", "neax_no_dedup",
                             "replay"), "(2) Does the verifier do more than limit the growth frequency?"),
    "e3_der": ("replay", ("replay_lam1", "der", "derpp", "der_native", "derpp_native"),
               "(3) DER / DER++ vs Replay (reference = Replay)"),
    "e4_regimes": ("neax", ("replay", "static_final_channels", "static_large", "scheduled_matched"),
                   "(4) Other regimes (CIFAR-10, 5x buffer, wider net)"),
    "e5_related": ("neax", ("neax_zero_gate", "neax_gradmax", "headonly_matched", "den_style", "der_expand_style",
                            "replay"), "(5) Growth operators and published growth baselines"),
    "e6_verifier2": ("neax_kz", ("neax", "neax_gain_pos", "neax_gain0", "neax_kz_fixed", "neax_kz_wide",
                                 "kz_random_exact", "kz_static_final_channels", "kz_static_final_feat", "replay"),
                     "(6) Evidence-based verifier (reference = neax_kz)"),
    "e7_adaptive": ("neax_adaptive", ("neax", "neax_adaptive_z0", "neax_adaptive_iddedup", "adaptive_random_exact",
                                      "adaptive_random_matched", "adaptive_static_final_channels",
                                      "adaptive_static_final_feat", "replay"),
                    "(7) Adaptive-horizon verifier (reference = neax_adaptive)"),
    "sweep": ("neax", ("replay", "static_final_channels"), "Width study"),
    "main": ("neax", ("replay", "static_large", "static_final_channels", "scheduled_matched", "der", "derpp", "ewc",
                      "lwf", "naive"), "Main table"),
}


def experiment_tables(df: pd.DataFrame, name: str) -> Dict[str, pd.DataFrame]:
    """The tables that answer one experiment: descriptive (mean ± sd) and paired (Holm per benchmark)."""
    ref, others, title = REPORTS[name]
    df = best_static(df) if name == "e1_static" else df
    keep = [ref, *others]
    sub = df[df["method"].isin(keep)]
    out = {"descriptive": main_table(sub, keep)}
    for metric in ACC_METRICS:
        pt = paired_table(sub, ref, metric, methods=others)
        if not pt.empty:
            out[f"paired_{metric}"] = pt
    return out


def paired_for_print(pt: pd.DataFrame) -> pd.DataFrame:
    """Compact view of ``paired_table`` for markdown."""
    cols = ["benchmark", "method", "n", "diff", "ci_lo", "ci_hi", "dz", "wins", "p_perm_holm", "p_t_holm",
            "diff_over_sd_ref", "n_needed", "verdict"]
    v = pt[[c for c in cols if c in pt.columns]].copy()
    v["95% CI"] = [f"[{a:+.2f}, {b:+.2f}]" for a, b in zip(v.pop("ci_lo"), v.pop("ci_hi"))]
    for c in ("p_perm_holm", "p_t_holm"):
        v[c] = [f"{x:.4f}" if not math.isnan(x) else "-" for x in v[c]]
    if "n_needed" in v:
        v["n_needed"] = ["-" if not math.isfinite(x) else str(int(x)) for x in v["n_needed"]]
    v["wins"] = [f"{int(w)}/{int(n)}" for w, n in zip(v["wins"], v["n"])]
    v = v.drop(columns=["n"])
    order = ["benchmark", "method", "diff", "95% CI", "wins", "dz", "p_perm_holm", "p_t_holm", "diff_over_sd_ref",
             "n_needed", "verdict"]
    return v[[c for c in order if c in v.columns]].rename(columns={
        "diff": "diff (pp)", "p_perm_holm": "p (perm, Holm)", "p_t_holm": "p (t, Holm)",
        "diff_over_sd_ref": "diff / SD(ref)", "n_needed": "seeds for 80% power"})


def write_report(df: pd.DataFrame, pf: pd.DataFrame, out_dir, experiments: Optional[Sequence[str]] = None,
                 plots: bool = True) -> List[Path]:
    """Write markdown/CSV/LaTeX/PNG files for every experiment that has data. Returns the written paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    def put(name: str, text: str):
        p = out_dir / name
        p.write_text(text, encoding="utf-8")
        written.append(p)

    present = set(best_static(df)["method"].unique()) if len(df) else set()
    n_seeds = df.groupby(["benchmark", "method"])["seed"].nunique() if len(df) else pd.Series(dtype=int)
    header = ["# NEAX results\n",
              f"{len(df)} runs, {df['benchmark'].nunique() if len(df) else 0} benchmarks, "
              f"{df['method'].nunique() if len(df) else 0} methods; seeds per (benchmark, method): "
              f"{int(n_seeds.min()) if len(n_seeds) else 0}-{int(n_seeds.max()) if len(n_seeds) else 0}.\n",
              "Differences are *reference minus method* in percentage points, paired by seed; "
              "p values are exact sign-flip permutation tests (and paired t), Holm-adjusted within each "
              "benchmark; 'inconclusive' means 'not distinguishable from zero with these seeds', not 'equal'.\n"]
    if len(df) and (df["dev"].any() or df["debug"].any()):
        header.append("**WARNING: contains development-split or debug runs; do not report these numbers.**\n")
    if len(df):
        full = best_static(df)
        t = main_table(df)
        t.to_csv(out_dir / "all_methods.csv", index=False)
        written.append(out_dir / "all_methods.csv")
        put("all_methods.md", to_markdown(t))
        put("all_methods.tex", to_latex(t, caption="Mean $\\pm$ SD over seeds.", label="tab:all"))
        summarize(full).to_csv(out_dir / "summary.csv", index=False)
        written.append(out_dir / "summary.csv")
    sections = []
    for name in (experiments or REPORTS):
        ref, others, title = REPORTS[name]
        needed = {ref} | set(others)
        if not len(df) or ref not in present or not ((needed - {ref}) & present):
            continue
        tabs = experiment_tables(df, name)
        sections.append(f"\n## {title}\n")
        sections.append(to_markdown(tabs["descriptive"]) + "\n")
        tabs["descriptive"].to_csv(out_dir / f"{name}_descriptive.csv", index=False)
        for metric in ACC_METRICS:
            pt = tabs.get(f"paired_{metric}")
            if pt is None:
                continue
            pt.to_csv(out_dir / f"{name}_paired_{metric}.csv", index=False)
            written.append(out_dir / f"{name}_paired_{metric}.csv")
            sections.append(f"\n**{LABELS[metric]}: {ref} minus method**\n\n" + to_markdown(paired_for_print(pt)) + "\n")
            if plots and metric == "average_accuracy":
                forest_plot(pt, out_dir / f"{name}_forest.png", title=title)
                written.append(out_dir / f"{name}_forest.png")
        mt = matching_table(df, others) if "target_expansions" in df else pd.DataFrame()
        if len(mt):
            mt.to_csv(out_dir / f"{name}_matching.csv", index=False)
            written.append(out_dir / f"{name}_matching.csv")
            sections.append("\n**Count-matched controls: realised vs target expansions** (short_seeds > 0 means the "
                            "control grew less than the method it is compared with)\n\n" + to_markdown(mt) + "\n")
        if name in COMPUTE_REPORTS and "compute_updates" in df:
            ct = compute_table(df, [ref, *others])
            if len(ct):
                ct.to_csv(out_dir / f"{name}_compute.csv", index=False)
                written.append(out_dir / f"{name}_compute.csv")
                sections.append("\n**Compute (millions of gradient updates, verifier branches included) and size**\n\n"
                                + to_markdown(ct) + "\n")
    if len(pf):
        for method in ("neax_kz", "neax_adaptive"):
            sr = stop_reason_summary(pf, method)
            if len(sr):
                sr.to_csv(out_dir / f"verifier_stops_{method}.csv", index=False)
                written.append(out_dir / f"verifier_stops_{method}.csv")
                sections.append(f"\n## Why the '{method}' probes stopped\n\n" + to_markdown(sr) + "\n")
        for method in ("neax", "neax_kz", "neax_adaptive"):
            ks = kappa_summary(pf, method)
            if len(ks):
                fname = "verifier_kappa.csv" if method == "neax" else f"verifier_kappa_{method}.csv"
                ks.to_csv(out_dir / fname, index=False)
                written.append(out_dir / fname)
                sections.append(f"\n## Verifier diagnostics (kappa of the '{method}' runs)\n\n" + to_markdown(ks) + "\n"
                                "\n`|kappa|<2se_%` is the share of probes whose kappa cannot be distinguished from zero; "
                                "`acc@t_%` is the share that would be accepted with threshold t. "
                                "A verifier that works should reject some probes with clearly negative kappa and "
                                "accept some with clearly positive kappa; if most probes are within 2 SE of zero the "
                                "accept/reject decision is close to random and the random-acceptance control (E2) is the "
                                "relevant comparison.\n")
    if plots and len(df):
        for b in df["benchmark"].unique():
            pareto_plot(best_static(df), out_dir / f"pareto_{b}.png", b)
            written.append(out_dir / f"pareto_{b}.png")
    put("report.md", "\n".join(header + sections) + "\n")
    return written
