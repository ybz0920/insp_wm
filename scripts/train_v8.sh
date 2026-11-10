#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
RUNTIME="${INSP_PYTHON_RUNTIME:-$ROOT/scripts/python_runtime.sh}"
bash "$RUNTIME" scripts/restore_dataset.py --verify-only
# Fresh optimizer, same V7 initialization and V8 recipe; not bit-exact resume.
exec bash train_whole_8.sh --name "${1:-whole_v8_retrain_$(date +%Y%m%d_%H%M%S)}" \
  --data-folder data_whole_v4 --init-from checkpoints/bootstrap/v7_init.pt \
  --steps 2000 --feedback-version 7 --lr 1e-4 --hold-task-boundary --balance-stages
