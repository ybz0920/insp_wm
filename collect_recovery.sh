#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$ROOT/logs"
RUNTIME="${INSP_PYTHON_RUNTIME:-$ROOT/scripts/python_runtime.sh}"
pids=()
for gpu in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES="$gpu" MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet bash "$RUNTIME" "$ROOT/collect.py" --worker "$gpu" --workers 8 --episodes 256 --start 30000 --out data_recovery_v1 --recovery > "$ROOT/logs/recovery_${gpu}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
