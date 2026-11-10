#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$ROOT/logs"
RUNTIME="${INSP_PYTHON_RUNTIME:-$ROOT/scripts/python_runtime.sh}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONUNBUFFERED=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1
exec bash "$RUNTIME" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 "$ROOT/train.py" "$@"
