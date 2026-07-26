#!/usr/bin/env bash
set -uo pipefail
cd /work/heesu/qwen-quant-eval
export PATH=/usr/local/cuda/bin:$PATH
LOG=runs/setup-logs/q8_lcb.log
cleanup(){ pkill -f "llama-server.*--port 8081" 2>/dev/null; }
trap cleanup EXIT INT TERM
echo "[$(date -u +%H:%M:%S)] LiveCodeBench GPU7" | tee "$LOG"
start=$(date +%s)
CUDA_VISIBLE_DEVICES=7 uv run qeval run \
  --config configs/experiments/qwen36_q8_llama_cpp.yaml \
  --set benchmark.id=livecodebench \
  --set benchmark.dataset_path=datasets/prepared/livecodebench/examples.jsonl \
  --set 'evaluation.evaluators=["code_execution","latency"]' \
  --set engine.endpoint=http://127.0.0.1:8081 >>"$LOG" 2>&1
ec=$?
echo "[$(date -u +%H:%M:%S)] done exit=$ec wall=$(( $(date +%s) - start ))s" | tee -a "$LOG"
exit $ec
