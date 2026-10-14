#!/usr/bin/env bash
# The three quant rungs of the final SWE-bench Verified board — Q8_0, Q4_K_M,
# IQ2_M — in PARALLEL, one GPU and one port each, same seeds and shards as the
# BF16 baseline. Each rung is an ordinary run_final_swebench_verified.sh
# invocation (preflight-gated per rung: weights, engine, envs, images, GPU,
# port), so a rung that fails preflight does not stop the others.
#
#   ./scripts/evaluations/run_final_quant_rungs.sh --dry-run        # preflight all three
#   ./scripts/evaluations/run_final_quant_rungs.sh                  # shard 00, seeds 42 43 44
#   ./scripts/evaluations/run_final_quant_rungs.sh 00 01            # specific shards
#
#   QEVAL_RUNG_GPUS="4 5 1"      nvidia-smi index per rung, order q8 q4km iq2m
#                                (default: 4 5 1 — the two A6000s used by BF16
#                                plus one Ada; set to what is free)
#   QEVAL_RUNG_PORTS="8282 8283 8284"
#   QEVAL_FINAL_SEEDS, QEVAL_ALLOW_SHARED_GPU pass through.
#
# Docker load: three agents + their evaluations run concurrently; eval
# container names are unique per invocation since 08-18 §3, so rungs cannot
# collide on the same instance.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

RUNGS=(q8 q4km iq2m)
read -r -a GPUS  <<< "${QEVAL_RUNG_GPUS:-4 5 1}"
read -r -a PORTS <<< "${QEVAL_RUNG_PORTS:-8282 8283 8284}"
[ ${#GPUS[@]} -eq 3 ] && [ ${#PORTS[@]} -eq 3 ] || { echo "need exactly 3 GPUs and 3 ports (q8 q4km iq2m)" >&2; exit 2; }

mkdir -p runs/campaign-logs
echo "[$(date -u +%H:%M:%S)] quant rungs: ${RUNGS[*]} on GPUs ${GPUS[*]} ports ${PORTS[*]} args: $*"
pids=()
for i in 0 1 2; do
  rung="${RUNGS[$i]}"
  QEVAL_FINAL_EXPERIMENT="configs/experiments/final_${rung}_llama_cpp.yaml" \
  QEVAL_FINAL_GPUS="${GPUS[$i]}" QEVAL_FINAL_PORT="${PORTS[$i]}" \
    ./scripts/evaluations/run_final_swebench_verified.sh "$@" \
    > "runs/campaign-logs/final-${rung}-llama-cpp.nohup.log" 2>&1 &
  pids+=($!)
  echo "[$(date -u +%H:%M:%S)] ${rung}: GPU ${GPUS[$i]} port ${PORTS[$i]} pid ${pids[$i]} -> runs/campaign-logs/final-${rung}-llama-cpp.log"
  sleep 2
done
for i in 0 1 2; do
  wait "${pids[$i]}"; ec=$?
  echo "[$(date -u +%H:%M:%S)] ${RUNGS[$i]} finished exit=${ec}"
done
echo "[$(date -u +%H:%M:%S)] all quant rungs finished"
