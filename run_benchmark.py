#!/usr/bin/env python3
"""Run several methods of ONE benchmark on several seeds.

    python run_benchmark.py --benchmark cifar100_w050 --methods replay neax --seeds 0 1 2 --out results

Results go to ``<out>/<benchmark>/<method>_seed<k>.json``. With ``--resume`` a result is reused only
if its fingerprint (code version, benchmark, method, seed, full configuration, schedule, anchor)
matches, so changing a hyper-parameter recomputes exactly the affected runs. Methods that need the
NEAX run of the same seed (static nets of NEAX's final size, count-matched controls, random acceptance)
use it automatically: ``neax`` (or ``neax_kz`` for the controls of the evidence-based verifier, see
``MethodSpec.anchor_method``) is run (or loaded) first even if it was not requested.

Use ``--dev-fraction 0.1`` to evaluate on a stratified hold-out of the TRAINING data instead of the
test data (hyper-parameter tuning; results go to a separate folder by convention, see tune.py).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from neax import methods as M
from neax import protocol as P
from neax import resolve as RS
from neax.results import atomic_json, load_config_file, load_json, parse_set_args


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--benchmark", required=True, choices=sorted(P.BENCHMARKS))
    p.add_argument("--methods", nargs="+", required=True, choices=sorted(M.METHODS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(P.DEFAULT_SEEDS))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:1")
    p.add_argument("--config", default=None, help="JSON with 'all' / 'benchmarks' / 'methods' overrides")
    p.add_argument("--set", dest="set_args", action="append", default=[], metavar="KEY=VALUE",
                   help="override a NEAXConfig field for every method (repeatable)")
    p.add_argument("--dev-fraction", type=float, default=None,
                   help="evaluate on a held-out fraction of the TRAINING data (tuning only)")
    p.add_argument("--max-train-per-class", type=int, default=None, help="DEBUG ONLY")
    p.add_argument("--max-test-per-class", type=int, default=None, help="DEBUG ONLY")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="reuse results whose fingerprint matches")
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    bench = P.get_benchmark(args.benchmark)
    file_cfg = load_config_file(args.config)
    cli_set = parse_set_args(args.set_args)
    methods = P.order_methods(args.methods)
    debug = args.max_train_per_class is not None or args.max_test_per_class is not None

    if args.dry_run:
        for seed in args.seeds:
            for m in methods:
                print(f"{args.benchmark:28s} {m:24s} seed {seed}  -> {P.result_path(args.out, args.benchmark, m, seed)}")
        return 0

    # heavy imports only when really running
    from neax.data import build_data
    from neax.runner import online_steps, run_one
    from neax.utils import get_device

    device = str(get_device(args.device))
    for seed in args.seeds:
        data = None
        anchors = {}                                    # method -> result of this seed (only methods that anchor others)
        for method in methods:
            spec = M.get(method)
            dest = P.result_path(args.out, args.benchmark, method, seed)
            anchor = anchors.get(spec.anchor_method) if spec.anchor else None
            anchor_summary = anchor["summary"] if anchor is not None else None
            if spec.anchor and anchor_summary is None:
                raise RuntimeError(f"{method} needs '{spec.anchor_method}' of seed {seed}, which is missing")
            cfg, count = RS.resolve_config(bench, method, seed, file_cfg, cli_set, device, anchor_summary)
            if data is None:
                data = build_data(bench, seed, args.data_root, args.dev_fraction,
                                  args.max_train_per_class, args.max_test_per_class)
            steps = RS.schedule_steps(method, cfg, count, online_steps(bench, data), seed)
            fp = RS.run_fingerprint(bench, method, seed, cfg, steps, args.dev_fraction,
                                    anchor["fingerprint"] if spec.anchor else None,
                                    {"debug": debug, "max_train_per_class": args.max_train_per_class,
                                     "max_test_per_class": args.max_test_per_class})
            if args.resume and dest.exists():
                old = load_json(dest)
                if old.get("fingerprint") == fp:
                    print(f"[skip] {dest} (fingerprint matches)", flush=True)
                    if P.is_anchor_method(method):
                        anchors[method] = old
                    continue
                print(f"[redo] {dest}: configuration changed", flush=True)
            print(f"[run ] {args.benchmark} {method} seed {seed} on {device}", flush=True)
            t0 = time.time()
            result = run_one(bench, method, seed, cfg, data, steps, args.num_workers)
            result["fingerprint"] = fp
            result["protocol"].update(dev_fraction=args.dev_fraction, debug=debug,
                                      anchor_fingerprint=anchor["fingerprint"] if spec.anchor else None)
            if spec.anchor:
                result["protocol"]["anchor_summary"] = {k: anchor["summary"].get(k) for k in
                                                       ("params_final", "n_expansions", "n_proposals",
                                                        "n_policy_accepted")}
            if data.dev_info is not None:
                result["protocol"]["dev_split"] = data.dev_info
            atomic_json(dest, result)
            m = result["metrics"]
            print(f"[done] {method} seed {seed}: A_cl={100 * m['average_accuracy']:.2f} "
                  f"final={100 * m['final_accuracy']:.2f} forget={100 * m['forgetting']:.2f} "
                  f"params={result['summary']['params_final']:,} exp={result['summary']['n_expansions']} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            if P.is_anchor_method(method):
                anchors[method] = result
    return 0


if __name__ == "__main__":
    sys.exit(main())
