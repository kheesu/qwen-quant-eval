#!/usr/bin/env bash
# Run one benchmark suite pinned to one GPU, on its own port.
#
#   ./scripts/evaluations/run_suite_on_gpu.sh <gpu> <suite> <port> <manifest> <log> [experiment]
#
# <experiment> defaults to the Q8 config. Pass it explicitly to run a different
# precision — the weight-quant ladder runs the same suite against each of
# qwen36_{bf16,q8,q4}_llama_cpp.yaml, and managed launch starts the right model
# from whichever one is named.
#
# Two guards learned the hard way:
#  * cleanup trap — a killed run must not leave llama-server holding GPU memory.
#  * preflight    — refuse to start if the GPU already has a foreign compute
#                   process or the port is taken. We cannot *reserve* a GPU
#                   without root (`nvidia-smi -c EXCLUSIVE_PROCESS` needs
#                   privileges), so the best we can do is not start on a dirty
#                   one, and record interference with gpu_sentry.sh for runs
#                   where something lands mid-flight.
#     Set QEVAL_ALLOW_SHARED_GPU=1 to proceed anyway (timing results will not be
#     clean; accuracy is unaffected).
set -uo pipefail
cd /work/heesu/qwen-quant-eval
export PATH=/usr/local/cuda/bin:$PATH
GPU="$1"; SUITE="$2"; PORT="$3"; MANIFEST="$4"; LOG="$5"
EXPERIMENT="${6:-configs/experiments/qwen36_q8_llama_cpp.yaml}"
if [ ! -f "$EXPERIMENT" ]; then
  echo "REFUSING: experiment config not found: ${EXPERIMENT}" >&2
  exit 4
fi
cleanup(){ pkill -f "llama-server.*--port ${PORT}" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

mkdir -p "$(dirname "$LOG")"
echo "[$(date -u +%H:%M:%S)] start GPU=$GPU suite=$SUITE port=$PORT experiment=$EXPERIMENT" | tee "$LOG"

# --- preflight: port free? ------------------------------------------------- #
if ss -ltn 2>/dev/null | grep -q ":${PORT} "; then
  echo "REFUSING: port ${PORT} is already in use — pick another." | tee -a "$LOG"
  exit 2
fi

# --- preflight: GPU unoccupied? ------------------------------------------- #
GPU_UUID="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader \
            | awk -F', ' -v g="$GPU" '$1==g {print $2}')"
FOREIGN="$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name \
           --format=csv,noheader 2>/dev/null \
           | awk -F',' -v u="$GPU_UUID" '$1 ~ u' | grep -v llama-server || true)"
if [ -n "$FOREIGN" ]; then
  echo "GPU ${GPU} already has a foreign compute process:" | tee -a "$LOG"
  echo "$FOREIGN" | sed 's/^/  /' | tee -a "$LOG"
  if [ "${QEVAL_ALLOW_SHARED_GPU:-0}" != "1" ]; then
    echo "REFUSING: timing would be contaminated. Set QEVAL_ALLOW_SHARED_GPU=1 to override." \
      | tee -a "$LOG"
    exit 3
  fi
  echo "QEVAL_ALLOW_SHARED_GPU=1 set — proceeding; timing results are NOT clean." | tee -a "$LOG"
fi

start=$(date +%s)
CUDA_VISIBLE_DEVICES="$GPU" uv run qeval suite run \
  --suite "$SUITE" \
  --experiment "$EXPERIMENT" \
  --set engine.endpoint=http://127.0.0.1:${PORT} \
  --suite-manifest "$MANIFEST" >>"$LOG" 2>&1
ec=$?
echo "[$(date -u +%H:%M:%S)] done exit=$ec wall=$(( $(date +%s) - start ))s" | tee -a "$LOG"
exit 0   # exit 0 so the trap's pkill can't mask the real status (see log)
