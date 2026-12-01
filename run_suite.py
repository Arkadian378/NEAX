#!/usr/bin/env python3
"""Run the experiments that answer the review points (and the main table).

    python run_suite.py --list
    python run_suite.py --experiment smoke --device cpu                  # ~minutes, synthetic data
    python run_suite.py --experiment e1_static e2_verifier --seeds 0-9 --device cuda
    python run_suite.py --experiment all --seeds 0-9 --dry-run           # just print the commands

One ``run_benchmark.py`` call per (experiment, benchmark). Results of a method that appears in several
experiments (``neax``, ``replay``, ...) are computed once and reused thanks to the fingerprints.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List

from neax import methods as M
from neax import protocol as P

ROOT = Path(__file__).resolve().parent
RUNNABLE = [n for n in P.EXPERIMENTS if n != "smoke"]


def parse_seeds(tokens: List[str]) -> List[int]:
    """['0-4', '7', '9,10'] -> [0, 1, 2, 3, 4, 7, 9, 10]"""
    out: List[int] = []
    for tok in tokens:
        for part in str(tok).split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-", 1)
                out.extend(range(int(a), int(b) + 1))
            else:
                out.append(int(part))
    seen, uniq = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


def commands(args) -> List[List[str]]:
    names = RUNNABLE if "all" in args.experiment else args.experiment
    cmds, done = [], set()
    for name in names:
        exp = P.get_experiment(name)
        benches = [b for b in exp.benchmarks if not args.benchmarks or b in args.benchmarks]
        all_methods = [m for m in exp.methods if not args.methods or m in args.methods]
        for b in benches:
            # Avalanche-native reference rows exist only where the official Avalanche stream is used
            methods = [m for m in all_methods if M.get(m).family != "native"
                       or (b in P.NATIVE_BENCHMARKS and not args.skip_native)]
            if not methods:
                continue
            key = (b, tuple(methods))
            if key in done:
                continue
            done.add(key)
            seeds = parse_seeds(args.seeds) if args.seeds else (
                list(P.TUNING_SEEDS[:1]) if name == "smoke" else list(P.DEFAULT_SEEDS))
            cmd = [sys.executable, str(ROOT / "run_benchmark.py"), "--benchmark", b, "--methods", *methods,
                   "--seeds", *map(str, seeds), "--out", str(args.out), "--data-root", str(args.data_root),
                   "--device", args.device, "--resume"]
            if args.config:
                cmd += ["--config", args.config]
            for s in args.set_args:
                cmd += ["--set", s]
            if args.num_workers:
                cmd += ["--num-workers", str(args.num_workers)]
            cmds.append(cmd)
    return cmds


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="describe the experiments and exit")
    p.add_argument("--experiment", nargs="+", default=[], help=f"one or more of {sorted(P.EXPERIMENTS)} or 'all'")
    p.add_argument("--seeds", nargs="+", default=None, help="e.g. 0-9 (default 0-9; 30 for smoke)")
    p.add_argument("--benchmarks", nargs="+", default=None, help="restrict to these benchmarks")
    p.add_argument("--methods", nargs="+", default=None, help="restrict to these methods")
    p.add_argument("--skip-native", action="store_true", help="skip Avalanche-native methods (EWC/LwF/DER native)")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--device", default="auto")
    p.add_argument("--config", default=None, help="config JSON (e.g. configs/tuned.json written by tune.py)")
    p.add_argument("--set", dest="set_args", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--keep-going", action="store_true", help="continue after a failed command")
    args = p.parse_args(argv)

    if args.list or not args.experiment:
        for e in P.EXPERIMENTS.values():
            print(f"{e.name:12s} {e.question}")
            print(f"{'':12s} benchmarks: {', '.join(e.benchmarks)}")
            print(f"{'':12s} methods:    {', '.join(e.methods)}\n")
        return 0

    args.out, args.data_root = args.out.resolve(), args.data_root.resolve()      # subprocesses run in ROOT
    if args.config:
        args.config = str(Path(args.config).resolve())
    cmds = commands(args)
    print(f"{len(cmds)} run_benchmark call(s)")
    status = 0
    for i, cmd in enumerate(cmds, 1):
        print(f"\n[{i}/{len(cmds)}] " + subprocess.list2cmdline(cmd), flush=True)
        if args.dry_run:
            continue
        rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
        if rc != 0:
            status = rc
            print(f"FAILED (exit {rc})", flush=True)
            if not args.keep_going:
                return rc
    return status


if __name__ == "__main__":
    sys.exit(main())
