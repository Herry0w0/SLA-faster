#!/usr/bin/env bash
set -euo pipefail

# Galbot One G1 30 Hz streaming real-robot client for SLA + FASTER
SLA_DIR="/home/jiangxirui/g1/SLA"
PY="${PY:-/mnt/data3/jiangxirui/conda_envs/sla_faster/bin/python}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8001}"
PROMPT="${PROMPT:-Separate the parcels on the conveyor to create a gap}"

cd "$SLA_DIR"
exec "$PY" scripts/infer_g1_faster_async.py \
  --host "$HOST" \
  --port "$PORT" \
  --fps 30 \
  --mode streaming \
  --delay 3 \
  --exec-horizon 8 \
  --early-stop-actions 8 \
  --prompt "$PROMPT" \
  "$@"
