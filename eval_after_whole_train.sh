#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$ROOT/logs"
for iteration in $(seq 1 90); do
 if test -f "$ROOT/training/whole_mainline_v1/complete.json"; then break; fi
 sleep 10
done
test -f "$ROOT/training/whole_mainline_v1/complete.json"
export CUDA_VISIBLE_DEVICES=0 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet OMP_NUM_THREADS=2
exec bash "${INSP_PYTHON_RUNTIME:-$ROOT/scripts/python_runtime.sh}" "$ROOT/evaluate_whole.py" --checkpoint "$ROOT/training/whole_mainline_v1/best.pt" --name whole_neural_validation_v1 --seed 40048 --video > "$ROOT/logs/whole_neural_validation_v1.log" 2>&1
