#!/usr/bin/env bash
# Main table: all methods under one protocol on the five benchmarks of the paper (seeds 0-9 by default).
#   SEEDS=0-4 DEVICE=cuda bash scripts/run_main.sh
# Thin wrapper: the logic lives in scripts/pipeline.py (also usable on Windows without bash:
#   python scripts/pipeline.py main). Honours $PYTHON, $DEVICE, $SEEDS, $OUT, $CONFIG.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${PYTHON:-python}" scripts/pipeline.py main "$@"
