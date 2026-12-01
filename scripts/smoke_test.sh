#!/usr/bin/env bash
# Wiring check of the whole suite on synthetic data: no dataset download, CPU only.
#   1. static checks and the torch-free tests   2. the PyTorch tests   3. the 'smoke' experiment
#   4. a tiny tuning run   5. the analysis on the smoke results
# Synthetic results are random-prototype data: they say NOTHING about the method.
# Thin wrapper: the logic lives in scripts/pipeline.py (also usable on Windows without bash:
#   python scripts/pipeline.py smoke). Honours $PYTHON, $DEVICE, $SEEDS, $OUT, $CONFIG.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${PYTHON:-python}" scripts/pipeline.py smoke "$@"
