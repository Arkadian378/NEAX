#!/usr/bin/env bash
# Experiment e6_verifier2: the evidence-based verifier against neax / gain_pos / random acceptance / static nets
# (docs/VERIFIER_V2.md). Run `tune.sh` first, then `python scripts/pipeline.py tune_kz`.
#   SEEDS=0-9 DEVICE=cuda bash scripts/run_verifier2.sh
# Thin wrapper: the logic lives in scripts/pipeline.py (also usable on Windows without bash:
#   python scripts/pipeline.py verifier2). Honours $PYTHON, $DEVICE, $SEEDS, $OUT, $CONFIG.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${PYTHON:-python}" scripts/pipeline.py verifier2 "$@"
