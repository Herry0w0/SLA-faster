#!/usr/bin/env bash
set -euo pipefail

# Streaming FASTER WebSocket server for Galbot One G1 (SLA + FASTER)
SLA_DIR="/home/jiangxirui/g1/SLA"
PY="/mnt/data3/jiangxirui/conda_envs/sla_faster/bin/python"

CKPT_DIR="${1:?Usage: $0 <checkpoint_dir> [port] [early_stop_actions]}"
PORT="${2:-8001}"
EARLY_STOP="${3:-8}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.5

cd "$SLA_DIR"
exec "$PY" scripts/serve_policy.py \
  --port="$PORT" \
  --use-custom-sample-kwargs \
  --infer-time-schedule=HAS \
  --alpha=0.6 \
  --u0=0.9 \
  --streaming \
  --early-stop-actions="$EARLY_STOP" \
  policy:checkpoint \
  --policy.config=train_g1_parcel_gapping_faster \
  --policy.dir="$CKPT_DIR"
