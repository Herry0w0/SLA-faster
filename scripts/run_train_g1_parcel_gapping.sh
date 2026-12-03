#!/usr/bin/env bash
set -euo pipefail

# Accelerated 2-GPU FSDP=2 fine-tuning script for Galbot One G1 parcel_gapping (SLA + FASTER Scheme B)
# Optimizations:
#   1) Offline pre-extracted OmniVGGT memmap cache (0s online align compute + full XLA BFC memory pool)
#   2) Single-layer SLA alignment (vla_layers_align=12) + relaxed Gemma/SigLIP remat policy
#   3) FASTER K=4 packed multi-suffix KV-cache reuse (15,000 steps)
#   4) VLM LoRA (gemma_2b_lora) + full-parameter action expert (gemma_300m) + SigLIP
SLA_DIR="/home/jiangxirui/g1/SLA"
PY="/mnt/data3/jiangxirui/conda_envs/sla_faster/bin/python"
EXP_NAME="${1:-parcel_gapping_sla_faster_rel50_lora_v1}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

cd "$SLA_DIR"

# Auto-detect PCIe P2P support on the selected 2-GPU pair unless explicitly set by caller
if [ -z "${NCCL_P2P_DISABLE+x}" ]; then
  P2P_OK="$("$PY" -c 'import torch; print(1 if torch.cuda.device_count() >= 2 and torch.cuda.can_device_access_peer(0, 1) else 0)' | tail -n 1)"
  if [ "$P2P_OK" = "1" ]; then
    echo "[INFO] PCIe P2P enabled between visible GPUs ($CUDA_VISIBLE_DEVICES)"
  else
    export NCCL_P2P_DISABLE=1
    echo "[INFO] PCIe P2P not available on GPUs ($CUDA_VISIBLE_DEVICES); setting NCCL_P2P_DISABLE=1"
  fi
fi

# Step 1: Ensure norm stats exist and match the configured repo_id
STATS_FILE="/mnt/data3/jiangxirui/train_outputs/sla_faster/assets/train_g1_parcel_gapping_faster/norm_stats.json"
STATS_STAMP="/mnt/data3/jiangxirui/train_outputs/sla_faster/assets/train_g1_parcel_gapping_faster/norm_stats.repo_id"
EXPECTED_REPO_ID="$("$PY" -c 'from openpi.training import config as _c; print(_c.get_config("train_g1_parcel_gapping_faster").data.repo_id)' | tail -n 1)"
if [ "${FORCE_RECOMPUTE_STATS:-0}" = "1" ] || [ ! -f "$STATS_FILE" ] || [ ! -f "$STATS_STAMP" ] || [ "$(cat "$STATS_STAMP")" != "$EXPECTED_REPO_ID" ]; then
  echo "[INFO] Computing norm stats for $EXPECTED_REPO_ID -> $STATS_FILE"
  XLA_PYTHON_CLIENT_PREALLOCATE=false "$PY" scripts/compute_norm_stats.py --config-name train_g1_parcel_gapping_faster
  printf '%s\n' "$EXPECTED_REPO_ID" > "$STATS_STAMP"
fi

# Step 2: Ensure offline OmniVGGT teacher feature cache is pre-extracted and complete (resumable)
ALIGN_CACHE_DIR="$("$PY" -c 'from openpi.training import config as _c; print(_c.get_config("train_g1_parcel_gapping_faster").load_SF_offline or "")' | tail -n 1)"
if [ -n "$ALIGN_CACHE_DIR" ] && [ "${SKIP_ALIGN_PRECOMPUTE:-0}" != "1" ]; then
  CACHE_READY="$("$PY" -c 'import json, pathlib, sys; p = pathlib.Path(sys.argv[1]) / "meta.json"; m = json.loads(p.read_text()) if p.is_file() else {}; print(1 if m.get("complete") and m.get("repo_id") == sys.argv[2] else 0)' "$ALIGN_CACHE_DIR" "$EXPECTED_REPO_ID" | tail -n 1)"
  if [ "$CACHE_READY" != "1" ]; then
    echo "[INFO] Pre-extracting offline OmniVGGT feature cache -> $ALIGN_CACHE_DIR (resumable on GPUs $CUDA_VISIBLE_DEVICES)"
    XLA_PYTHON_CLIENT_PREALLOCATE=false "$PY" scripts/precompute_align_cache.py \
      --config-name train_g1_parcel_gapping_faster \
      --output-dir "$ALIGN_CACHE_DIR" \
      --batch-size-per-gpu="${PRECOMPUTE_BATCH_SIZE:-64}" \
      --num-workers="${PRECOMPUTE_NUM_WORKERS:-4}"
  else
    echo "[INFO] Offline OmniVGGT feature cache ready: $ALIGN_CACHE_DIR"
  fi
fi

# Step 3: Launch accelerated training with XLA BFC memory pool enabled
CKPT_EXP_DIR="/mnt/data3/jiangxirui/train_outputs/sla_faster/train_g1_parcel_gapping_faster/$EXP_NAME"
EXTRA_ARGS=("${@:2}")
HAS_RESUME_OR_OVERWRITE=0
for arg in "${EXTRA_ARGS[@]}"; do
  case "$arg" in
    --overwrite|--overwrite=*|--resume|--resume=*|--no-resume)
      HAS_RESUME_OR_OVERWRITE=1
      ;;
  esac
done
if [ -d "$CKPT_EXP_DIR" ] && [ "$HAS_RESUME_OR_OVERWRITE" = "0" ]; then
  echo "[INFO] Existing experiment dir detected at $CKPT_EXP_DIR; enabling --resume (empty dir starts fresh at step 0)"
  EXTRA_ARGS=(--resume "${EXTRA_ARGS[@]}")
fi

export OPENPI_DISABLE_PLATFORM_ALLOCATOR=1
export XLA_PYTHON_CLIENT_PREALLOCATE=true
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.90}"
unset XLA_PYTHON_CLIENT_ALLOCATOR || true

echo "[INFO] Launching accelerated SLA + FASTER (Scheme B) training: exp_name=$EXP_NAME on GPUs $CUDA_VISIBLE_DEVICES"
exec "$PY" scripts/train_align.py train_g1_parcel_gapping_faster \
  --exp-name="$EXP_NAME" \
  --num-train-steps="${NUM_TRAIN_STEPS:-15000}" \
  --save-interval="${SAVE_INTERVAL:-3000}" \
  "${EXTRA_ARGS[@]}"
