#!/usr/bin/env bash
# Record which processes are resident on which GPUs, for the duration of a run.
#
# Telemetry's per-GPU memory total can only *hint* at interference (our own
# server's buffers also grow). This is the authoritative signal: actual PIDs per
# GPU from nvidia-smi's compute-apps table. Any PID that is not one of ours means
# the GPU was shared, which invalidates wall-clock / throughput / power results
# for that interval (accuracy is unaffected — sharing does not change what tokens
# get generated).
#
# We cannot *prevent* sharing without root (`nvidia-smi -c EXCLUSIVE_PROCESS`
# needs privileges we don't have), so the practical guarantee is: measure it, and
# discard or qualify contaminated timing.
#
#   ./scripts/evaluations/gpu_sentry.sh [interval_seconds] [outfile]
#
# Appends one JSON line per poll. Analyse with:
#   uv run python scripts/evaluations/audit_gpu_isolation.py --sentry <outfile>
set -uo pipefail
INTERVAL="${1:-10}"
OUT="${2:-runs/setup-logs/gpu_sentry.jsonl}"
mkdir -p "$(dirname "$OUT")"

# uuid -> index map (stable for the life of the driver)
declare -A IDX
while IFS=', ' read -r index uuid; do
  IDX["$uuid"]="$index"
done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)

echo "gpu_sentry: polling every ${INTERVAL}s -> $OUT" >&2
while true; do
  ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  apps="$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name \
            --format=csv,noheader 2>/dev/null)"
  entries=""
  # Split on comma ONLY: used_memory arrives as "554 MiB" (contains a space).
  while IFS=',' read -r uuid pid mem name; do
    uuid="${uuid# }"; pid="${pid# }"; mem="${mem# }"; name="${name# }"
    [ -z "${uuid:-}" ] && continue
    gpu="${IDX[$uuid]:--1}"
    mem_mib="${mem%% *}"
    [ -n "$entries" ] && entries="$entries,"
    entries="$entries{\"gpu\":$gpu,\"pid\":$pid,\"mib\":${mem_mib:-0},\"name\":\"$name\"}"
  done <<< "$apps"
  printf '{"timestamp":"%s","apps":[%s]}\n' "$ts" "$entries" >> "$OUT"
  sleep "$INTERVAL"
done
