#!/usr/bin/env bash
# SWE-bench-Live MultiLang, post-release C cell, 50 tasks, ONE seed, on two
# GPUs (journal 10-19). The quick contamination check: a seeded uniform sample
# of 50 of the 74 post-release C tasks (subsets/post_release_c50.json), gold-
# validated once (subsets/post_release_c50_goldstable.json), seed 42 only.
#
# Sequential on QEVAL_LIVE_GPUS (default 4,5): BF16 (needs both cards), then
# in parallel IQ2_M on the first card and Q4_K_M on the second. Q8_0 is
# skipped by default (null vs BF16 on every Verified seed; added back 10-21
# via QEVAL_LIVE_Q8_SEEDS_A/B at the user's request). Every lane is a
# preflight-gated run_final_swe_bench_live.sh invocation; the harness profile
# is the Verified one (calls75-wall3600s-tools300, mini's 60 s per-command
# timeout included), so the cell differs from Verified only in the benchmark.
#
#   ./scripts/evaluations/run_final_live_c50.sh --dry-run
#   ./scripts/evaluations/run_final_live_c50.sh
#
# Completing the board (added 10-21): per-lane seed knobs, defaults reproduce
# the original seed-42 cell. An empty list skips that lane.
#   QEVAL_LIVE_BF16_SEEDS   phase 1, BF16 on both GPUs          (default: $SEEDS)
#   QEVAL_LIVE_QUANT_SEEDS  phase 2, IQ2_M on A and Q4_K_M on B (default: $SEEDS)
#   QEVAL_LIVE_Q8_SEEDS_A   Q8_0 after IQ2_M on GPU A           (default: none)
#   QEVAL_LIVE_Q8_SEEDS_B   Q8_0 after Q4_K_M on GPU B          (default: none)
# Q8 on lane B gets log/sentry label live-multilang-b, so two concurrent Q8
# lanes never share a master log or sentry file; the condition is unchanged.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

LIST="${QEVAL_LIVE_LIST:-post_release_c50_goldstable}"
SEEDS="${QEVAL_LIVE_SEEDS:-42}"
LOG_DIR=runs/campaign-logs
IFS=',' read -r -a TWO <<< "${QEVAL_LIVE_GPUS:-4,5}"
[ ${#TWO[@]} -eq 2 ] || { echo "QEVAL_LIVE_GPUS must name exactly two GPUs" >&2; exit 2; }
mkdir -p "${LOG_DIR}"
stamp() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }

BF16_SEEDS="${QEVAL_LIVE_BF16_SEEDS-${SEEDS}}"
QUANT_SEEDS="${QEVAL_LIVE_QUANT_SEEDS-${SEEDS}}"
Q8_SEEDS_A="${QEVAL_LIVE_Q8_SEEDS_A:-}"
Q8_SEEDS_B="${QEVAL_LIVE_Q8_SEEDS_B:-}"

run_lane() {  # experiment gpus port seeds label [launcher args...]
  local exp="$1" gpus="$2" port="$3" seeds="$4" label="$5"; shift 5
  [ -n "${seeds}" ] || { stamp "skip ${exp} (no seeds)"; return 0; }
  QEVAL_FINAL_EXPERIMENT="${exp}" QEVAL_FINAL_GPUS="${gpus}" QEVAL_FINAL_PORT="${port}" \
  QEVAL_FINAL_SEEDS="${seeds}" QEVAL_FINAL_LABEL="${label}" \
    ./scripts/evaluations/run_final_swe_bench_live.sh "$@" "${LIST}"
}
pids=(); names=()
start_lane() {  # name cmd...
  local name="$1"; shift
  ( "$@" ) > "${LOG_DIR}/live-c50-${name}.nohup.log" 2>&1 &
  pids+=($!); names+=("$name")
  stamp "lane ${name} pid $! -> ${LOG_DIR}/live-c50-${name}.nohup.log"
  sleep 2
}
wait_lanes() {
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}"; ec=$?
    stamp "lane ${names[$i]} finished exit=${ec}"
  done
  pids=(); names=()
}

stamp "live C cell: list ${LIST}, GPUs ${TWO[0]},${TWO[1]}; bf16 [${BF16_SEEDS}] quants [${QUANT_SEEDS}] q8 A [${Q8_SEEDS_A}] q8 B [${Q8_SEEDS_B}]; args: $*"
if [ -n "${BF16_SEEDS}" ]; then
  stamp "phase 1: BF16 on GPUs ${TWO[0]},${TWO[1]}"
  start_lane bf16 run_lane configs/experiments/final_bf16_llama_cpp.yaml "${TWO[0]},${TWO[1]}" 8295 "${BF16_SEEDS}" live-multilang "$@"
  wait_lanes
fi
stamp "phase 2: IQ2_M then Q8_0 on GPU ${TWO[0]} | Q4_K_M then Q8_0 on GPU ${TWO[1]}"
lane_a() { run_lane configs/experiments/final_iq2m_llama_cpp.yaml "${TWO[0]}" 8296 "${QUANT_SEEDS}" live-multilang "$@"
           run_lane configs/experiments/final_q8_llama_cpp.yaml "${TWO[0]}" 8298 "${Q8_SEEDS_A}" live-multilang "$@"; }
lane_b() { run_lane configs/experiments/final_q4km_llama_cpp.yaml "${TWO[1]}" 8297 "${QUANT_SEEDS}" live-multilang "$@"
           run_lane configs/experiments/final_q8_llama_cpp.yaml "${TWO[1]}" 8299 "${Q8_SEEDS_B}" live-multilang-b "$@"; }
start_lane iq2m lane_a "$@"
start_lane q4km lane_b "$@"
wait_lanes
stamp "live C cell: all lanes finished"
