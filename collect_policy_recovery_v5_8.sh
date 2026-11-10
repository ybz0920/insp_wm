#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$ROOT/logs"
pids=()
for gpu in 0 1 2 3 4 5 6 7; do
 CUDA_VISIBLE_DEVICES="$gpu" MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 bash "${INSP_PYTHON_RUNTIME:-$ROOT/scripts/python_runtime.sh}" "$ROOT/collect_policy_recovery.py" --worker "$gpu" --policy-run whole_mainline_v5 --out data_whole_interventions_v5 --seed-base 700000 > "$ROOT/logs/recovery_v5_${gpu}.log" 2>&1 &
 pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
