#!/usr/bin/env bash
# Run one screening half on one GPU, with cleanup so a kill frees the GPU
# (managed llama-server is killed on exit — the leak fix from the BF16 attempt).
set -uo pipefail
GPU="$1"; SUITE="$2"; PORT="$3"; MANIFEST="$4"; LOG="$5"
cleanup(){ pkill -f "llama-server.*--port ${PORT}" 2>/dev/null; }
trap cleanup EXIT INT TERM
export PATH=/usr/local/cuda/bin:$PATH
echo "[$(date -u +%H:%M:%S)] start GPU=$GPU suite=$SUITE port=$PORT" | tee "$LOG"
start=$(date +%s)
CUDA_VISIBLE_DEVICES="$GPU" uv run qeval suite run \
  --suite "$SUITE" \
  --experiment configs/experiments/qwen36_q8_llama_cpp.yaml \
  --set engine.endpoint=http://127.0.0.1:${PORT} \
  --suite-manifest "$MANIFEST" >>"$LOG" 2>&1
ec=$?
echo "[$(date -u +%H:%M:%S)] done exit=$ec wall=$(( $(date +%s) - start ))s" | tee -a "$LOG"
exit $ec
