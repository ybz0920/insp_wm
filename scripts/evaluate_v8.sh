#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
RUNTIME="${INSP_PYTHON_RUNTIME:-$ROOT/scripts/python_runtime.sh}"
NAME="${1:-v8_replay_$(date +%Y%m%d_%H%M%S)}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
bash "$RUNTIME" audit_robot_assets.py
bash "$RUNTIME" evaluate_whole.py --checkpoint checkpoints/v8/planner.pt --name "$NAME" --seed 40048 --video
bash "$RUNTIME" audit_neural_safety.py --name "$NAME"
bash "$RUNTIME" audit_kinematics.py --name "$NAME"
bash "$RUNTIME" audit_mission_finish.py --name "$NAME"
bash "$RUNTIME" scripts/check_run.py "$NAME"
