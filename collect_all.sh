#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME="${INSP_PYTHON_RUNTIME:-$ROOT/scripts/python_runtime.sh}"
mkdir -p "$ROOT/logs"
pids=()
for gpu in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES="$gpu" MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet bash "$RUNTIME" "$ROOT/collect.py" --worker "$gpu" --workers 8 --episodes 128 --out data_v1 > "$ROOT/logs/collect_${gpu}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
