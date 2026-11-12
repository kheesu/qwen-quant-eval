#!/usr/bin/env bash
# SWE-bench-Live MultiLang, post-release cell (journal 10-18): the final-board
# launcher pointed at datasets/prepared/swe-bench-live-multilang. Everything
# else — experiment/rung, seeds, GPUs, port, preflight — is
# run_final_swebench_verified.sh's, unchanged.
#
#   ./scripts/evaluations/run_final_swe_bench_live.sh --dry-run
#   ./scripts/evaluations/run_final_swe_bench_live.sh                       # BF16, GPUs 4,5, seeds 42 43 44
#   ./scripts/evaluations/run_final_swe_bench_live.sh post_release_rust     # one language
#   QEVAL_FINAL_EXPERIMENT=configs/experiments/final_q8_llama_cpp.yaml \
#   QEVAL_FINAL_GPUS=4 QEVAL_FINAL_PORT=8282 ./scripts/evaluations/run_final_swe_bench_live.sh
#
# Arguments are id-list stems under the prepared dir's subsets/. Default: the
# six non-empty per-language post-release lists, in one invocation per seed,
# so `language` is the run's `subset` condition
# (select_cells(subset_contains="post_release_rust", seed=N)) and the six run
# dirs pool back into one benchmark id like the Verified shards. After
# `prepare_final_live_cells.sh validate-gold live` has run, pass the
# `post_release_all_<lang>_goldstable` lists instead (QEVAL_LIVE_GOLDSTABLE=1
# selects them).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

PREPARED=datasets/prepared/swe-bench-live-multilang
LANGS=(js rust java c cpp cs)   # go/ts have 0 post-release instances at the pinned revision
PASS=(); LISTS=()
for a in "$@"; do case "$a" in --dry-run) PASS+=("$a") ;; *) LISTS+=("$a") ;; esac; done
if [ ${#LISTS[@]} -eq 0 ]; then
  for l in "${LANGS[@]}"; do
    if [ "${QEVAL_LIVE_GOLDSTABLE:-0}" = "1" ]; then LISTS+=("post_release_all_${l}_goldstable"); else LISTS+=("post_release_${l}"); fi
  done
fi
QEVAL_FINAL_PREPARED="${PREPARED}" \
QEVAL_FINAL_LABEL="${QEVAL_FINAL_LABEL:-live-multilang}" \
  exec ./scripts/evaluations/run_final_swebench_verified.sh ${PASS[@]+"${PASS[@]}"} "${LISTS[@]}"
