#!/usr/bin/env bash
# Tables, paired statistics (Holm), verifier diagnostics and plots from results/ -> analysis/report.md
# Thin wrapper: the logic lives in scripts/pipeline.py (also usable on Windows without bash:
#   python scripts/pipeline.py analyze). Honours $PYTHON, $DEVICE, $SEEDS, $OUT, $CONFIG.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${PYTHON:-python}" scripts/pipeline.py analyze "$@"
