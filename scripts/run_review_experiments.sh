#!/usr/bin/env bash
# The experiments that answer the review points (see docs/EXPERIMENTS.md): e1_static, e2_verifier,
# e3_der, e4_regimes, e5_related and the width sweep. Resumable; results are shared between experiments.
#   SEEDS=0-9 DEVICE=cuda bash scripts/run_review_experiments.sh [--skip-native]
# Thin wrapper: the logic lives in scripts/pipeline.py (also usable on Windows without bash:
#   python scripts/pipeline.py review). Honours $PYTHON, $DEVICE, $SEEDS, $OUT, $CONFIG.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${PYTHON:-python}" scripts/pipeline.py review "$@"
