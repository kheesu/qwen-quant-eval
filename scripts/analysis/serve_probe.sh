#!/usr/bin/env bash
# Serve one responder for the Experiment 1 state-swap probe.
#
#   ./serve_probe.sh bf16|iq2m
#
# The command is the final board's recorded server_command.json verbatim
# (results/unlimited-step-6h-vllm-20261104/compatibility/<model>/) with five
# documented changes, none of which touch the sampling distribution:
#   --port 8282 -> 8283                (avoid clashing with a campaign server)
#   --max-num-seqs 1 -> ${SEQS:-32}    (the board served the agent loop one
#                                       slot at a time; the probe is a batch
#                                       scoring job)
#   --max-num-batched-tokens 8192 -> 16384   (prefill throughput)
#   --reasoning-parser qwen3 REMOVED        (recording only, not behaviour)
#   --seed REMOVED                     (the board pinned a seed per run;
#                                       the probe draws N samples per state
#                                       and a pinned seed makes them identical)
#
# On the removal: the chat template pre-opens '<think>\n' as the generation
# prompt, so the model's output carries only the CLOSING '</think>'. vLLM's
# qwen3 reasoning parser needs the opening tag, so it stripped the thinking
# and returned reasoning_content='' -- the deliberation was generated and
# then discarded (confirmed against /v1/completions, where the raw text shows
# full reasoning before '</think>'). The board thinks on 100% of its
# assistant messages, and deliberation length is a primary secondary measure
# here, so the parser is dropped and the probe splits '</think>' itself. The
# prompt and the sampler are untouched; only response post-processing moves.
#
# Recorded caveat: the board ran llama.cpp with GGUF BF16; this serves vLLM,
# and the BF16 responder uses the safetensors weights because GGUF BF16 was
# never verified against the vLLM GGUF plugin (only Q8_0/Q4_K_M/IQ2_M were).
set -euo pipefail

RUNG="${1:?usage: serve_probe.sh bf16|iq2m}"
SHARED=/mnt/dsc_capstone_shared/team3
PORT="${PORT:-8283}"
SEQS="${SEQS:-32}"
LOGDIR="${LOGDIR:-$HOME/team3_projects/quant/reports/exp1_state_swap/logs}"
mkdir -p "$LOGDIR"

# --- preflight -------------------------------------------------------------
if ss -ltn 2>/dev/null | grep -q ":${PORT} "; then
  echo "port ${PORT} is already in use" >&2; exit 1
fi
mapfile -t USED < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
for row in "${USED[@]}"; do
  idx="${row%%,*}"; mem="${row##*, }"
  if [ "$mem" -ge 1024 ]; then
    echo "GPU ${idx} already holds ${mem} MiB - refusing to start" >&2; exit 1
  fi
done
avail_kb=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
if [ "$avail_kb" -lt $((20 * 1024 * 1024)) ]; then
  echo "host MemAvailable below 20 GiB ($avail_kb kB) - refusing (11-09 limit)" >&2; exit 1
fi

COMMON=(
  --host 127.0.0.1 --port "$PORT"
  --served-model-name qwen3.6-27b
  --tensor-parallel-size 4
  --dtype bfloat16 --kv-cache-dtype bfloat16
  --max-model-len 131072
  --max-num-seqs "$SEQS"
  --max-num-batched-tokens 16384
  --gpu-memory-utilization 0.90
  --generation-config vllm
  --override-generation-config '{"max_new_tokens":126976}'
  --language-model-only
  --enable-auto-tool-choice --tool-call-parser qwen3_coder
  --enable-prefix-caching --enable-chunked-prefill
)

case "$RUNG" in
  bf16)
    BIN="$SHARED/tools/vllm-0.25.1-env/bin/vllm"
    MODEL="$SHARED/models/qwen36-27b-bf16"
    ARGS=("${COMMON[@]}")
    ;;
  iq2m)
    BIN="$SHARED/tools/vllm-0.25.1-gguf-e2b8ad5-env/bin/vllm"
    MODEL="$SHARED/models/qwen36-27b-gguf-iq2-m/Qwen_Qwen3.6-27B-IQ2_M.gguf"
    ARGS=("${COMMON[@]}"
      --tokenizer "$SHARED/models/qwen36-27b-bf16"
      --hf-config-path "$SHARED/models/qwen36-27b-bf16"
      --chat-template "$SHARED/models/qwen36-27b-bf16/chat_template.jinja"
      --quantization gguf --load-format gguf
      --model-loader-extra-config "{\"mm_proj\": \"$SHARED/models/qwen36-27b-gguf-bartowski-projector/mmproj-Qwen_Qwen3.6-27B-bf16.gguf\"}"
    )
    ;;
  q4km)
    BIN="$SHARED/tools/vllm-0.25.1-gguf-e2b8ad5-env/bin/vllm"
    MODEL="$SHARED/models/qwen36-27b-gguf-q4-k-m/Qwen_Qwen3.6-27B-Q4_K_M.gguf"
    ARGS=("${COMMON[@]}"
      --tokenizer "$SHARED/models/qwen36-27b-bf16"
      --hf-config-path "$SHARED/models/qwen36-27b-bf16"
      --chat-template "$SHARED/models/qwen36-27b-bf16/chat_template.jinja"
      --quantization gguf --load-format gguf
      --model-loader-extra-config "{\"mm_proj\": \"$SHARED/models/qwen36-27b-gguf-bartowski-projector/mmproj-Qwen_Qwen3.6-27B-bf16.gguf\"}"
    )
    ;;
  *) echo "unknown rung: $RUNG (want bf16, q4km, or iq2m)" >&2; exit 2 ;;
esac

LOG="$LOGDIR/server_${RUNG}.log"
echo "serving $RUNG on port $PORT, max-num-seqs $SEQS"
echo "log: $LOG"
printf '%s\n' "$BIN serve $MODEL ${ARGS[*]}" > "$LOGDIR/server_${RUNG}.cmd"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
exec "$BIN" serve "$MODEL" "${ARGS[@]}" >>"$LOG" 2>&1
