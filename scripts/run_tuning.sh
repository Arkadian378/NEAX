#!/usr/bin/env bash
# Hyper-parameter selection on a hold-out of the TRAINING data (seeds 30-32); writes configs/tuned.json.
#   baselines first (Replay 4, DER 4, DER++ 6 candidates), then NEAX (18 candidates). Resumable.
# Thin wrapper: the logic lives in scripts/pipeline.py (also usable on Windows without bash:
#   python scripts/pipeline.py tune). Honours $PYTHON, $DEVICE, $SEEDS, $OUT, $CONFIG.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${PYTHON:-python}" scripts/pipeline.py tune "$@"
