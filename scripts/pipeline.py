#!/usr/bin/env python3
"""Cross-platform launcher for the whole workflow (Windows PowerShell, macOS, Linux; no bash needed).

    python scripts/pipeline.py smoke      # 0. wiring check on synthetic data, CPU only. Run this first.
    python scripts/pipeline.py tune       # 1. hyper-parameters on a development split -> configs/tuned.json
    python scripts/pipeline.py main       # 2. main table (all methods, one protocol)
    python scripts/pipeline.py review     # 3. experiments e1 ... e5 + width sweep (the review points)
    python scripts/pipeline.py tune_kz    # 3b. evidence-based verifier: (z, min_gain) on the dev split (after 'tune')
    python scripts/pipeline.py verifier2  # 3c. experiment e6: evidence-based verifier vs neax / gain_pos / random / static
    python scripts/pipeline.py analyze    # 4. tables, paired tests, verifier diagnostics -> analysis/report.md
    python scripts/pipeline.py tune_adaptive  # 3d. adaptive-horizon verifier: (z, min_gain, cap) on the dev split
    python scripts/pipeline.py adaptive   # 3e. experiment e7: adaptive-horizon verifier vs neax / random / static
    python scripts/pipeline.py all        # tune -> tune_kz -> main -> review -> verifier2 -> analyze (not e7)

Common options (the environment variables DEVICE, SEEDS, OUT and CONFIG of the ``.sh`` scripts are still honoured):

    --device auto|cpu|cuda|cuda:1     --seeds 0-9     --out results     --config configs/tuned.json
    --dry-run                         print the commands without running them

Any other option is passed on to the underlying script, e.g.
``python scripts/pipeline.py review --skip-native`` or ``python scripts/pipeline.py main --benchmarks cifar100_w050``.
The commands run with the same Python interpreter that runs this file, so activate the virtual environment first.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
REVIEW_EXPERIMENTS = ["e1_static", "e2_verifier", "e3_der", "e4_regimes", "e5_related", "sweep"]
STEPS = ("smoke", "tune", "tune_kz", "tune_adaptive", "main", "review", "verifier2", "adaptive", "analyze")
COMMANDS = STEPS + ("all",)
ALL_COMMANDS = ("tune", "tune_kz", "main", "review", "verifier2", "analyze")   # the adaptive verifier is opt-in

Step = Tuple[str, List[str]]


def _config_args(config: Optional[str], root: Path) -> Tuple[List[str], Optional[str]]:
    """``--config`` argument: explicit file, else configs/tuned.json when it exists, else the code defaults."""
    if config:
        return ["--config", config], None
    tuned = root / "configs" / "tuned.json"
    if tuned.is_file():
        return ["--config", "configs/tuned.json"], (
            "[info] using configs/tuned.json (pass --config configs/default.json to use the paper defaults)")
    return [], None


def build_steps(command: str, *, device: str = "auto", seeds: str = "0-9", out: str = "results",
                config: Optional[str] = None, extra: Sequence[str] = (), python: Optional[str] = None,
                root: Path = ROOT) -> Tuple[List[Step], List[str]]:
    """Return ``([(title, argv), ...], info_lines)`` for ``command``. Pure function: runs nothing."""
    py = python or sys.executable
    extra = list(extra)
    cfg, info = _config_args(config, root)
    infos = [info] if info else []
    seed_list = seeds.split()           # "0-9" or "0 1 2" (the .sh scripts accepted both)

    if command == "smoke":
        return [
            ("1. static checks (syntax, imports, names, config fields)", [py, "scripts/check_static.py"]),
            ("1b. torch-free tests", [py, "tests/run_torchfree.py"]),
            ("2. PyTorch tests", [py, "tests/run_torchfree.py", "--with-torch"]),
            ("3. smoke experiment (synthetic data)",
             [py, "run_suite.py", "--experiment", "smoke", "--device", "cpu", "--out", "results_smoke",
              "--seeds", "30"]),
            ("4. tuning wiring (synthetic data, 2 candidates per group)",
             [py, "tune.py", "--benchmark", "synthetic", "--limit", "2", "--seeds", "30", "--device", "cpu",
              "--out", "results_smoke_dev", "--write", str(Path("results_smoke_dev") / "tuned.json")]),
            ("4b. tuning wiring of the evidence-based verifier (merges into the same file)",
             [py, "tune.py", "--groups", "kz", "--benchmark", "synthetic", "--limit", "2", "--seeds", "30",
              "--device", "cpu", "--out", "results_smoke_dev", "--recipe", str(Path("results_smoke_dev") / "tuned.json"),
              "--write", str(Path("results_smoke_dev") / "tuned.json")]),
            ("4c. tuning wiring of the adaptive-horizon verifier (merges into the same file)",
             [py, "tune.py", "--groups", "adaptive", "--benchmark", "synthetic", "--limit", "2", "--seeds", "30",
              "--device", "cpu", "--out", "results_smoke_dev", "--recipe", str(Path("results_smoke_dev") / "tuned.json"),
              "--write", str(Path("results_smoke_dev") / "tuned.json")]),
            ("5. analysis of the smoke results",
             [py, "analyze.py", "all", "--results", "results_smoke", "--out", "analysis_smoke", "--no-plots"]),
        ], []
    if command == "tune":
        return [("hyper-parameter selection (development split, seeds 30-32)",
                 [py, "tune.py", "--groups", "replay", "der", "derpp", "neax", "--device", device,
                  "--out", "results_dev", "--write", str(Path("configs") / "tuned.json")] + extra)], []
    if command == "tune_kz":
        return [("verifier v2: (z, min_gain) on the development split, inheriting the tuned NEAX recipe",
                 [py, "tune.py", "--groups", "kz", "--device", device, "--out", "results_dev",
                  "--write", str(Path("configs") / "tuned.json")] + extra)], []
    if command == "tune_adaptive":
        return [("adaptive-horizon verifier: (z, min_gain, cap) on the development split, inheriting the NEAX recipe",
                 [py, "tune.py", "--groups", "adaptive", "--device", device, "--out", "results_dev",
                  "--write", str(Path("configs") / "tuned.json")] + extra)], []
    if command == "adaptive":
        return [("experiment e7: adaptive-horizon (MCTS-inspired) verifier",
                 [py, "run_suite.py", "--experiment", "e7_adaptive", "--seeds", *seed_list,
                  "--device", device, "--out", out, *cfg, *extra])], infos
    if command == "verifier2":
        return [("experiment e6: evidence-based verifier",
                 [py, "run_suite.py", "--experiment", "e6_verifier2", "--seeds", *seed_list,
                  "--device", device, "--out", out, *cfg, *extra])], infos
    if command == "main":
        return [("main table", [py, "run_suite.py", "--experiment", "main", "--seeds", *seed_list,
                                "--device", device, "--out", out, *cfg, *extra])], infos
    if command == "review":
        return [("review experiments e1 ... e5 + sweep",
                 [py, "run_suite.py", "--experiment", *REVIEW_EXPERIMENTS, "--seeds", *seed_list,
                  "--device", device, "--out", out, *cfg, *extra])], infos
    if command == "analyze":
        return [("analysis", [py, "analyze.py", "all", "--results", out, "--out", "analysis", *extra])], []
    raise ValueError(f"unknown command {command!r}; choose one of {COMMANDS}")


def _env() -> Dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"                 # the reports contain kappa, +- ... : never depend on the Windows code page
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run(steps: Sequence[Step], dry_run: bool = False, root: Path = ROOT) -> int:
    for title, argv in steps:
        print(f"\n== {title}", flush=True)
        print("   " + subprocess.list2cmdline(argv), flush=True)
        if dry_run:
            continue
        rc = subprocess.run(argv, cwd=str(root), env=_env()).returncode
        if rc != 0:
            print(f"\n[FAILED] step '{title}' exited with code {rc}", file=sys.stderr)
            return rc
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=COMMANDS)
    ap.add_argument("--device", default=os.environ.get("DEVICE", "auto"))
    ap.add_argument("--seeds", nargs="+", default=None,
                    help="e.g. 0-9 or 0 1 2 (default: $SEEDS or 0-9)")
    ap.add_argument("--out", default=os.environ.get("OUT", "results"))
    ap.add_argument("--config", default=os.environ.get("CONFIG") or None)
    ap.add_argument("--dry-run", action="store_true")
    a, extra = ap.parse_known_args(argv)
    seeds = " ".join(a.seeds) if a.seeds else os.environ.get("SEEDS", "0-9")

    commands = list(ALL_COMMANDS) if a.command == "all" else [a.command]
    if a.command == "smoke" and not a.dry_run:
        for d in ("results_smoke", "results_smoke_dev", "analysis_smoke"):
            shutil.rmtree(ROOT / d, ignore_errors=True)     # the smoke test always starts from scratch
    for c in commands:
        # configs/tuned.json is created by the 'tune' step, so the config is resolved per command
        steps, infos = build_steps(c, device=a.device, seeds=seeds, out=a.out, config=a.config,
                                   extra=extra if a.command != "all" else [])
        for line in infos:
            print(line)
        rc = run(steps, a.dry_run)
        if rc:
            return rc
    if a.command == "smoke" and not a.dry_run:
        print("\nSMOKE TEST PASSED. Next: python scripts/pipeline.py tune, then tune_kz, main, review, verifier2, analyze.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
