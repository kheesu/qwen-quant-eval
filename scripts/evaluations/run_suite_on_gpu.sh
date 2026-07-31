#!/usr/bin/env bash
set -uo pipefail
cd /work/heesu/qwen-quant-eval
export PATH=/usr/local/cuda/bin:$PATH
GPU="$1"; SUITE="$2"; PORT="$3"; MANIFEST="$4"; LOG="$5"
cleanup(){ pkill -f "llama-server.*--port ${PORT}" 2>/dev/null || true; }
trap cleanup EXIT INT TERM
echo "[$(date -u +%H:%M:%S)] start GPU=$GPU suite=$SUITE port=$PORT" | tee "$LOG"
start=$(date +%s)
CUDA_VISIBLE_DEVICES="$GPU" uv run qeval suite run \
  --suite "$SUITE" \
  --experiment configs/experiments/qwen36_q8_llama_cpp.yaml \
  --set engine.endpoint=http://127.0.0.1:${PORT} \
  --suite-manifest "$MANIFEST" >>"$LOG" 2>&1
ec=$?
echo "[$(date -u +%H:%M:%S)] done exit=$ec wall=$(( $(date +%s) - start ))s" | tee -a "$LOG"
exit 0   # exit 0 so the trap's pkill can't mask the real status (see log)
