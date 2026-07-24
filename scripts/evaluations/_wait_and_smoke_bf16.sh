#!/usr/bin/env bash
set -uo pipefail
cd /work/heesu/qwen-quant-eval
export PATH=/usr/local/cuda/bin:$PATH
LOG=runs/setup-logs/wait_run.log
BIN=.vendor/llama.cpp/build-cuda/bin/llama-server
DLOG=runs/setup-logs/download_bf16.log
BLOG=runs/setup-logs/build_cuda.log
log(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }

log "waiting for build + download (up to 120 min)"
for i in $(seq 1 720); do
  build_ok=0; dl_ok=0
  [ -x "$BIN" ] && build_ok=1
  grep -q "downloaded to" "$DLOG" 2>/dev/null && dl_ok=1
  # hard-fail fast if a producer died without finishing
  if ! pgrep -f build_cuda.sh >/dev/null && [ "$build_ok" -eq 0 ]; then log "FAIL: build process gone, no binary"; tail -20 "$BLOG"; exit 1; fi
  if ! pgrep -f dl_bf16.py >/dev/null && [ "$dl_ok" -eq 0 ]; then log "FAIL: download process gone, not complete"; tail -20 "$DLOG"; exit 1; fi
  if [ "$build_ok" -eq 1 ] && [ "$dl_ok" -eq 1 ]; then log "prereqs ready (build + download)"; break; fi
  sleep 10
done
[ -x "$BIN" ] || { log "FAIL: llama-server missing"; exit 1; }
grep -q "downloaded to" "$DLOG" || { log "FAIL: download incomplete"; exit 1; }

log "verifying BF16 model"
uv run qeval model verify --config configs/models/qwen36-27b-gguf-bf16.yaml >>"$LOG" 2>&1 || { log "FAIL: model verify"; tail -5 "$LOG"; exit 1; }

log "smoke run on GPU 2 (MMLU-Pro, 64 samples)"
CUDA_VISIBLE_DEVICES=2 uv run qeval run --config configs/experiments/qwen36_bf16_llama_cpp.yaml >>"$LOG" 2>&1
ec=$?
log "smoke exit=$ec"
tail -3 "$LOG"
exit $ec
