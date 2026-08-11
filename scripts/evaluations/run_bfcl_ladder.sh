#!/usr/bin/env bash
# BFCL v4 tool-calling ladder: every quantization rung over the frozen 316-item
# subset, three thirds at a time across GPUs 0-2.
#
# Rungs run SEQUENTIALLY (3 GPUs, 3 thirds each) rather than fanning all 18
# cells at once, because only GPUs 0-2 are in play here. Each rung's three
# thirds run concurrently, so a rung costs about a third of its GPU-hours in
# wall time, and a failing rung does not stop the ones after it.
#
#   ./scripts/evaluations/run_bfcl_ladder.sh
#
# Progress:  tail -f runs/campaign-logs/bfcl-<rung>-third<k>.log
set -uo pipefail   # NOT -e: one failing rung must not kill the campaign
cd /work/heesu/qwen-quant-eval

GPUS=(0 1 2)
PORTS=(8140 8141 8142)
RUNGS=(
  "bf16:configs/experiments/qwen36_bf16_llama_cpp.yaml"
  "q8:configs/experiments/qwen36_q8_llama_cpp.yaml"
  "q4km:configs/experiments/qwen36_q4_llama_cpp.yaml"
  "q3km:configs/experiments/qwen36_q3_llama_cpp.yaml"
  "iq3xs:configs/experiments/qwen36_iq3xs_llama_cpp.yaml"
  "iq2m:configs/experiments/qwen36_iq2m_llama_cpp.yaml"
)

mkdir -p runs/campaign-logs
echo "[$(date -u +%H:%M:%S)] bfcl ladder starting: ${#RUNGS[@]} rungs x 3 thirds on GPUs ${GPUS[*]}"

for entry in "${RUNGS[@]}"; do
  rung="${entry%%:*}"; experiment="${entry##*:}"
  if [ ! -f "$experiment" ]; then
    echo "[$(date -u +%H:%M:%S)] SKIP ${rung}: ${experiment} not found"
    continue
  fi
  echo "[$(date -u +%H:%M:%S)] === rung ${rung} ==="
  pids=()
  for k in 0 1 2; do
    ./scripts/evaluations/run_suite_on_gpu.sh "${GPUS[$k]}" \
      "configs/benchmark_suites/bfcl_third${k}.yaml" "${PORTS[$k]}" \
      "runs/bfcl-${rung}-third${k}.manifest.json" \
      "runs/campaign-logs/bfcl-${rung}-third${k}.log" \
      "$experiment" &
    pids+=($!)
  done
  # Wait for all three thirds before starting the next rung: they share the
  # same three GPUs, so overlapping rungs would fail the preflight.
  for p in "${pids[@]}"; do wait "$p"; done
  echo "[$(date -u +%H:%M:%S)] rung ${rung} done"
done

echo "[$(date -u +%H:%M:%S)] bfcl ladder complete"
