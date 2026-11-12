#!/usr/bin/env bash
# SWE-rebench leaderboard (Python), post-release cell (journal 10-18): the
# final-board launcher pointed at datasets/prepared/swe-rebench-python.
#
#   ./scripts/evaluations/run_final_swe_rebench.sh --dry-run
#   ./scripts/evaluations/run_final_swe_rebench.sh                         # post_release (clean), BF16, GPUs 4,5
#   ./scripts/evaluations/run_final_swe_rebench.sh post_release_goldstable # after validate-gold
#   ./scripts/evaluations/run_final_swe_rebench.sh post_cutoff_pre_release_2026-04   # optional, NOT clean
#   QEVAL_FINAL_EXPERIMENT=configs/experiments/final_iq2m_llama_cpp.yaml \
#   QEVAL_FINAL_GPUS=5 QEVAL_FINAL_PORT=8284 ./scripts/evaluations/run_final_swe_rebench.sh
#
# The pre-release April list is a separate id-list, hence a separate `subset`
# condition: it can never pool with the clean cell by accident.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

PREPARED=datasets/prepared/swe-rebench-python
PASS=(); LISTS=()
for a in "$@"; do case "$a" in --dry-run) PASS+=("$a") ;; *) LISTS+=("$a") ;; esac; done
[ ${#LISTS[@]} -eq 0 ] && LISTS=(post_release)
QEVAL_FINAL_PREPARED="${PREPARED}" \
QEVAL_FINAL_LABEL="${QEVAL_FINAL_LABEL:-rebench}" \
  exec ./scripts/evaluations/run_final_swebench_verified.sh ${PASS[@]+"${PASS[@]}"} "${LISTS[@]}"
