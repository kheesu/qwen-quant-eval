#!/usr/bin/env bash
set -uo pipefail
cd /work/heesu/qwen-quant-eval
export PATH=/usr/local/cuda/bin:$PATH
LOG=runs/setup-logs/conc16_timing.log
echo "[$(date -u +%H:%M:%S)] concurrency-16 run start (GPU2, 64 MMLU-Pro items)" | tee "$LOG"
start=$(date +%s)
CUDA_VISIBLE_DEVICES=2 uv run qeval run --config configs/experiments/qwen36_bf16_llama_cpp.yaml >>"$LOG" 2>&1
ec=$?
end=$(date +%s)
echo "[$(date -u +%H:%M:%S)] exit=$ec wall=$((end-start))s" | tee -a "$LOG"
tail -3 "$LOG"
exit $ec
