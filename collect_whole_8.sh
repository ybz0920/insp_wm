#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$ROOT/logs"
RUNTIME="${INSP_PYTHON_RUNTIME:-$ROOT/scripts/python_runtime.sh}"
pids=()
for gpu in 0 1 2 3 4 5 6 7; do
 CUDA_VISIBLE_DEVICES="$gpu" MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 bash "$RUNTIME" "$ROOT/collect_whole.py" --worker "$gpu" > "$ROOT/logs/collect_whole_${gpu}.log" 2>&1 &
 pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
