#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$ROOT/logs"
for iteration in $(seq 1 90); do
 if test -f "$ROOT/training/whole_mainline_v2/complete.json"; then break; fi
 sleep 10
done
test -f "$ROOT/training/whole_mainline_v2/complete.json"
RUNTIME="${INSP_PYTHON_RUNTIME:-$ROOT/scripts/python_runtime.sh}"
CK="$ROOT/training/whole_mainline_v2/best.pt"
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
CUDA_VISIBLE_DEVICES=0 bash "$RUNTIME" "$ROOT/evaluate_whole.py" --checkpoint "$CK" --name whole_neural_validation_v2 --seed 40048 --video > "$ROOT/logs/whole_neural_validation_v2.log" 2>&1
bash "$RUNTIME" "$ROOT/audit_neural_safety.py" --name whole_neural_validation_v2
bash "$RUNTIME" "$ROOT/export_whole.py" --run whole_mainline_v2
