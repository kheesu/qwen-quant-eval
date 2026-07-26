#!/usr/bin/env bash
set -uo pipefail
cd /work/heesu/qwen-quant-eval
export PATH=/usr/local/cuda/bin:$PATH
LOG=runs/setup-logs/q8_mbpp_rerun.log
cleanup(){ pkill -f "llama-server.*--port 8080" 2>/dev/null; }
trap cleanup EXIT INT TERM
echo "[$(date -u +%H:%M:%S)] MBPP+ re-run (fixed prompt) GPU6" | tee "$LOG"
start=$(date +%s)
CUDA_VISIBLE_DEVICES=6 uv run qeval run \
  --config configs/experiments/qwen36_q8_llama_cpp.yaml \
  --set benchmark.id=mbpp-plus \
  --set benchmark.dataset_path=datasets/prepared/mbpp-plus/examples.jsonl \
  --set benchmark.subset_ids_file=datasets/prepared/mbpp-plus/subsets/screen_150.json \
  --set 'evaluation.evaluators=["code_execution","latency"]' \
  --set engine.endpoint=http://127.0.0.1:8080 >>"$LOG" 2>&1
ec=$?
echo "[$(date -u +%H:%M:%S)] done exit=$ec wall=$(( $(date +%s) - start ))s" | tee -a "$LOG"
exit $ec
