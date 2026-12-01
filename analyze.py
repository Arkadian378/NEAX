#!/usr/bin/env python3
"""Turn result files into tables, paired statistics, verifier diagnostics and plots (no torch needed).

    python analyze.py all      --results results --out analysis      # everything below
    python analyze.py tables   --results results                      # mean ± SD per benchmark and method
    python analyze.py paired   --reference neax --metric average_accuracy
    python analyze.py verifier --results results                      # distribution of kappa and its SE
    python analyze.py experiments --only e1_static e2_verifier        # per-experiment reports

Reading guide
  * accuracies are in %, differences in percentage points (pp), "reference minus method";
  * paired by seed (same stream, same seed for every method), exact sign-flip permutation test and paired t,
    Holm-adjusted within each benchmark; 'inconclusive' means 'cannot be distinguished from zero', not 'equal';
  * 'static_final_best' is the best of the three matched-size static allocations chosen on the reported seeds,
    which favours the static baseline (conservative for the claim that NEAX is better).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from neax import analysis as A


def _load(args):
    df = A.load_frame(args.results, args.benchmarks)
    if df.empty:
        sys.exit(f"no result files found under {args.results}/<benchmark>/<method>_seed<k>.json")
    if not args.include_dev:
        df = df[~df["dev"] & ~df["debug"]]
        if df.empty:
            sys.exit("only development/debug runs found; pass --include-dev to analyse them")
    if args.methods:
        df = df[df["method"].isin(args.methods)]
    return df


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["all", "tables", "paired", "verifier", "experiments"])
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("analysis"))
    p.add_argument("--benchmarks", nargs="+", default=None)
    p.add_argument("--methods", nargs="+", default=None)
    p.add_argument("--reference", default="neax")
    p.add_argument("--metric", default="average_accuracy", choices=list(A.ACC_METRICS))
    p.add_argument("--only", nargs="+", default=None, choices=sorted(A.REPORTS), help="experiments to report")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--include-dev", action="store_true", help="also analyse development-split / debug runs")
    p.add_argument("--latex", action="store_true", help="also print a LaTeX table (tables command)")
    args = p.parse_args(argv)

    pd.set_option("display.width", 200, "display.max_columns", 30)
    df = _load(args)

    if args.command == "tables":
        t = A.main_table(df)
        print(A.to_markdown(t))
        if args.latex:
            print("\n" + A.to_latex(t))
        return 0
    if args.command == "paired":
        pt = A.paired_table(A.best_static(df), args.reference, args.metric)
        if pt.empty:
            sys.exit(f"reference method {args.reference!r} has no results")
        print(A.to_markdown(A.paired_for_print(pt)))
        return 0
    if args.command == "verifier":
        pf = A.probe_frame(args.results, args.benchmarks)
        if pf.empty:
            sys.exit("no probe records (run the 'neax' method first)")
        print(A.to_markdown(A.kappa_summary(pf, "neax")))
        return 0

    pf = A.probe_frame(args.results, args.benchmarks)
    files = A.write_report(df, pf, args.out, args.only, plots=not args.no_plots)
    print(f"wrote {len(files)} files to {args.out}/ (start with {args.out / 'report.md'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
