#!/usr/bin/env python3
"""Select hyper-parameters on a development split and write ``configs/tuned.json``.

    python tune.py --dry-run                              # list candidates and the commands
    python tune.py --groups replay der derpp --device cuda   # baselines first (cheap)
    python tune.py --groups neax --device cuda            # 18 NEAX candidates x 3 seeds
    python tune.py --select-only --write configs/tuned.json  # build the config from finished runs
    python tune.py --groups kz --device cuda --write configs/tuned.json   # evidence-based verifier (after neax)
    python tune.py --groups adaptive --device cuda --write configs/tuned.json   # adaptive-horizon verifier (after neax)

``--write`` MERGES the new selections into an existing file: groups that are not re-tuned keep their previous entries.
The ``kz`` group (docs/VERIFIER_V2.md) evaluates the new verifier with the NEAX recipe already selected in the
file given by ``--recipe`` (default ``configs/tuned.json``), so run it after ``neax`` and in a separate invocation.

Everything runs on a stratified 10% hold-out of the TRAINING set of Split CIFAR-100 (width 0.25,
P_max = 30,000: the development setting of Appendix A.2; --benchmark cifar100_w050 tunes on the main
benchmark) with the development seeds 30-32; the official test data are never touched (``collect`` refuses any result
that was not produced on the development split). Results of the reporting runs (seeds 0-9) are
unaffected: re-run the suite with ``--config configs/tuned.json`` to use the selection.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from neax import tuning as T
from neax.protocol import TUNING_SEEDS
from neax.results import atomic_json, load_json

ROOT = Path(__file__).resolve().parent


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--groups", nargs="+", default=list(T.DEFAULT_GROUPS), choices=list(T.GROUPS))
    p.add_argument("--recipe", type=Path, default=ROOT / "configs" / "tuned.json",
                   help="tuned config whose 'all' section (the NEAX recipe) the kz candidates inherit")
    p.add_argument("--seeds", nargs="+", type=int, default=list(TUNING_SEEDS))
    p.add_argument("--candidates", type=Path, default=ROOT / "configs" / "neax_candidates.json")
    p.add_argument("--out", type=Path, default=Path("results_dev"))
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--device", default="auto")
    p.add_argument("--benchmark", default=T.TUNING_BENCHMARK)
    p.add_argument("--dev-fraction", type=float, default=T.DEV_FRACTION)
    p.add_argument("--write", type=Path, default=None, help="write the tuned config here (e.g. configs/tuned.json)")
    p.add_argument("--select-only", action="store_true", help="do not run anything, only read finished runs")
    p.add_argument("--limit", type=int, default=None, help="DEBUG: only the first N candidates of each group")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    if set(args.seeds) & set(range(10)):
        p.error("seeds 0-9 are reporting seeds; tune on the development seeds 30-32")
    args.out, args.data_root = args.out.resolve(), args.data_root.resolve()      # subprocesses run in ROOT
    if args.write:
        args.write = args.write.resolve()
    rgroups = [g for g in args.groups if g in T.RECIPE_GROUPS]
    if rgroups and "neax" in args.groups:
        p.error(f"tune {rgroups} in a separate run AFTER 'neax' has been selected and written: they inherit the NEAX recipe")
    recipe = {}
    if rgroups:
        args.recipe = args.recipe.resolve()
        recipe = T.recipe_of(load_json(args.recipe)) if args.recipe.is_file() else {}
        print(f"[info] {'/'.join(rgroups)} candidates use the NEAX recipe of {args.recipe if args.recipe.is_file() else '(none: defaults)'}: "
              f"{json.dumps(recipe) if recipe else '{}'}")
    grids = T.grids(T.load_neax_candidates(args.candidates))
    max_params = T.max_params_of(args.benchmark)

    # ------------------------------------------------------------------ run
    for group in args.groups:
        cands = list(grids[group].items())[: args.limit]
        print(f"\n== {group}: {len(cands)} candidate(s) x seeds {args.seeds}")
        for name, ov in cands:
            cdir = args.out / group / name
            cfg_path = cdir / "config.json"
            cmd = [sys.executable, str(ROOT / "run_benchmark.py"), "--benchmark", args.benchmark,
                   "--methods", T.method_of(group), "--seeds", *map(str, args.seeds), "--out", str(cdir),
                   "--data-root", str(args.data_root), "--device", args.device, "--config", str(cfg_path),
                   "--dev-fraction", str(args.dev_fraction), "--resume"]
            print(f"  {name:55s} {json.dumps(ov)}")
            if args.dry_run:
                print("    " + subprocess.list2cmdline(cmd))
                continue
            if args.select_only:
                continue
            atomic_json(cfg_path, T.config_file_for(group, ov, recipe))
            rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
            if rc != 0:
                print(f"FAILED (exit {rc}) for {group}/{name}", flush=True)
                return rc
    if args.dry_run:
        return 0

    # --------------------------------------------------------------- select
    selection, report, incomplete = {}, {}, []
    for group in args.groups:
        names = list(grids[group])[: args.limit]
        res = T.collect(args.out / group, group, names, args.seeds, args.benchmark)
        gap = T.missing(res, args.seeds)
        if gap:
            incomplete += [f"{group}/{g}" for g in gap]
            continue
        reference = "default" if group == "neax" else names[0]      # kz/adaptive: names[0] = paper-like rule
        lb = T.leaderboard(res, max_params, reference)
        lb.to_csv(args.out / group / "leaderboard.csv", index=False)
        best = lb.iloc[0]["candidate"]
        selection[group] = grids[group][best]
        report[group] = {"selected": best, "overrides": grids[group][best], "n_candidates": len(names),
                         "leaderboard": lb.to_dict(orient="records")}
        if group in T.RECIPE_GROUPS:
            report[group]["neax_recipe"] = recipe
        print(f"\n== {group}: selected {best!r}  {json.dumps(grids[group][best])}")
        cols = ["candidate", "score", "score_sd", "final_acc", "avg_acc", "forgetting", "expansions", "params"]
        print(lb[cols].head(8).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        if group == "adaptive":
            print(f"   reference {names[0]!r} is the paper's threshold with the adaptive horizon; compare the selected "
                  "candidate with 'neax' AND with adaptive_random_exact before claiming anything (docs/VERIFIER_ADAPTIVE.md).")
        if group == "kz":
            print(f"   reference {names[0]!r} is the paper's rule written as kappa_z (it must match 'neax'); "
                  "if the selected candidate does not beat it by more than the seed SD, keep the paper's verifier.")
        if group == "neax":
            d = lb[lb["candidate"] == "default"].iloc[0]
            print(f"   default scores {d['score']:.3f} vs selected {lb.iloc[0]['score']:.3f}; "
                  "if the gap is within the seed SD the default is kept in the paper "
                  "(only 3 development seeds: treat rank differences below ~1 SD as noise).")
    if incomplete:
        print(f"\nincomplete (not selected): {len(incomplete)} missing run(s), e.g. {incomplete[:3]}")
    if args.write and selection:
        note = (f"Selected on the {int(args.dev_fraction * 100)}% training hold-out of {args.benchmark}, seeds "
                f"{args.seeds}, by S = 0.5*final + 0.5*average - 0.2*forgetting - 0.1*P/Pmax. "
                f"Groups: {sorted(selection)}. Candidate counts differ between groups "
                f"({', '.join(f'{g}={len(grids[g])}' for g in selection)}).")
        report_path = args.write.with_name(args.write.stem + "_report.json")
        previous = load_json(args.write) if args.write.is_file() else None
        old_report = load_json(report_path) if report_path.is_file() else {}
        if previous:
            note += " Merged into the existing file: groups not listed here keep their previous selection."
        atomic_json(args.write, T.merge_tuned(previous, selection, note))
        atomic_json(report_path, {**old_report, **report})
        print(f"\nwrote {args.write} and {args.write.with_name(args.write.stem + '_report.json')}")
    return 0 if not incomplete else 2


if __name__ == "__main__":
    sys.exit(main())
