#!/usr/bin/env bash
# RAISED-WALL SENSITIVITY CELL for the final SWE-bench Verified board.
#
# Re-runs ONLY the tasks each (rung, seed) board cut at the 3600 s wall, with
# the same seed, under the 21600 s profile
# (configs/harnesses/mini_swe_agent_swebench_wall21600.yaml). Every lane is an
# ordinary run_final_swebench_verified.sh invocation (preflight-gated), with
# QEVAL_FINAL_SUBSET_TEMPLATE pointing at that seed's wall-cut id-list
# (datasets/prepared/swe-bench-verified/subsets/wallcut/final-<rung>-seed{seed}.json)
# and QEVAL_FINAL_LABEL=wall21600 so logs/sentry never mix with the main board.
# The result is a separate condition (harness_profile calls75-wall21600s-tools300);
# it is read by substituting these outcomes into the main board per seed, never
# by pooling.
#
# Two layouts (QEVAL_WALLCUT_LAYOUT):
#   two-gpu (default) — the two GPUs of the baseline run, QEVAL_WALLCUT_GPUS="4,5".
#     Sequential: BF16 (needs both cards) seeds 42 43 44, then in parallel
#     IQ2_M on the first card and Q8_0 then Q4_K_M on the second.
#     NOTE: IQ2_M's main board ran on the Ada card (GPU 1); here it runs on an
#     A6000 (~25% slower decode). With a 21600 s wall that changes nothing
#     that binds (a full runaway call finishes in ~1.6 h), but it is a
#     hardware difference to record (journal 10-14 §3).
#   six-gpu — four parallel lanes, hardware matched per rung:
#     bf16-a GPUs 4,5 seed 42 | bf16-b GPUs 6,7 seeds 43 44 | iq2m GPU 1 | q8+q4km GPU 3
#
#   ./scripts/evaluations/run_wallcut_sensitivity.sh --dry-run
#   ./scripts/evaluations/run_wallcut_sensitivity.sh
#   QEVAL_WALLCUT_LAYOUT=six-gpu ./scripts/evaluations/run_wallcut_sensitivity.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

HARNESS=configs/harnesses/mini_swe_agent_swebench_wall21600.yaml
TEMPLATE_DIR=datasets/prepared/swe-bench-verified/subsets/wallcut
LABEL=wall21600
LOG_DIR=runs/campaign-logs
LAYOUT="${QEVAL_WALLCUT_LAYOUT:-two-gpu}"
IFS=',' read -r -a TWO <<< "${QEVAL_WALLCUT_GPUS:-4,5}"
mkdir -p "${LOG_DIR}"

run_lane() {  # name experiment gpus port seeds [launcher args...]
  local name="$1" exp="$2" gpus="$3" port="$4" seeds="$5"; shift 5
  local rung; rung="$(grep -E '^  name:' "${exp}" | head -1 | awk '{print $2}')"
  QEVAL_FINAL_EXPERIMENT="${exp}" QEVAL_FINAL_GPUS="${gpus}" QEVAL_FINAL_PORT="${port}" \
  QEVAL_FINAL_SEEDS="${seeds}" QEVAL_FINAL_HARNESS="${HARNESS}" QEVAL_FINAL_LABEL="${LABEL}" \
  QEVAL_FINAL_SUBSET_TEMPLATE="${TEMPLATE_DIR}/${rung%-llama-cpp}-seed{seed}.json" \
    ./scripts/evaluations/run_final_swebench_verified.sh "$@"
}
stamp() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }

pids=(); names=()
start_lane() {  # name -- runs the function body given as the rest of args in a subshell
  local name="$1"; shift
  ( "$@" ) > "${LOG_DIR}/wallcut-${name}.nohup.log" 2>&1 &
  pids+=($!); names+=("$name")
  stamp "lane ${name} pid $! -> ${LOG_DIR}/wallcut-${name}.nohup.log"
  sleep 2
}
wait_lanes() {
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}"; ec=$?
    stamp "lane ${names[$i]} finished exit=${ec}"
  done
  pids=(); names=()
}

case "${LAYOUT}" in
  two-gpu)
    [ ${#TWO[@]} -eq 2 ] || { echo "QEVAL_WALLCUT_GPUS must name exactly two GPUs" >&2; exit 2; }
    stamp "wall-cut sensitivity, two-gpu layout on GPUs ${TWO[0]},${TWO[1]}; args: $*"
    stamp "phase 1: BF16 seeds 42 43 44 on GPUs ${TWO[0]},${TWO[1]}"
    start_lane bf16 run_lane bf16 configs/experiments/final_bf16_llama_cpp.yaml "${TWO[0]},${TWO[1]}" 8291 "42 43 44" "$@"
    wait_lanes
    stamp "phase 2: IQ2_M on GPU ${TWO[0]} | Q8_0 then Q4_K_M on GPU ${TWO[1]}"
    start_lane iq2m run_lane iq2m configs/experiments/final_iq2m_llama_cpp.yaml "${TWO[0]}" 8293 "42 43 44" "$@"
    q8q4() { run_lane q8 configs/experiments/final_q8_llama_cpp.yaml "${TWO[1]}" 8294 "42 43 44" "$@"
             run_lane q4km configs/experiments/final_q4km_llama_cpp.yaml "${TWO[1]}" 8294 "42 43 44" "$@"; }
    start_lane q8q4 q8q4 "$@"
    wait_lanes
    ;;
  six-gpu)
    stamp "wall-cut sensitivity, six-gpu layout; args: $*"
    start_lane bf16-a run_lane bf16-a configs/experiments/final_bf16_llama_cpp.yaml 4,5 8291 "42" "$@"
    start_lane bf16-b run_lane bf16-b configs/experiments/final_bf16_llama_cpp.yaml 6,7 8292 "43 44" "$@"
    start_lane iq2m run_lane iq2m configs/experiments/final_iq2m_llama_cpp.yaml 1 8293 "42 43 44" "$@"
    q8q4() { run_lane q8 configs/experiments/final_q8_llama_cpp.yaml 3 8294 "42 43 44" "$@"
             run_lane q4km configs/experiments/final_q4km_llama_cpp.yaml 3 8294 "42 43 44" "$@"; }
    start_lane q8q4 q8q4 "$@"
    wait_lanes
    ;;
  *) echo "unknown QEVAL_WALLCUT_LAYOUT ${LAYOUT}" >&2; exit 2 ;;
esac
stamp "all wall-cut sensitivity lanes finished"
