#!/usr/bin/env bash
# Acquisition steps for the two POST-RELEASE cells (journal 10-18):
# SWE-bench-Live MultiLang (`live`) and SWE-rebench leaderboard (`rebench`).
# prepare_final_baseline.sh's contract: every step is expensive and/or
# network-bound, NONE of it is triggered by the harness, each step is
# idempotent and gated. Weights and the engine are the baseline's steps
# (prepare_final_baseline.sh weights/engine) and are not repeated here.
#
#   ./scripts/evaluations/prepare_final_live_cells.sh envs [live|rebench|all]
#   ./scripts/evaluations/prepare_final_live_cells.sh dataset [live|rebench|all]
#   ./scripts/evaluations/prepare_final_live_cells.sh images live [subset-stem ...]      # default post_release_all
#   ./scripts/evaluations/prepare_final_live_cells.sh images rebench [subset-stem ...]   # default post_release
#   ./scripts/evaluations/prepare_final_live_cells.sh validate-gold live [subset-stem] [runs] [workers]
#   ./scripts/evaluations/prepare_final_live_cells.sh validate-gold rebench [subset-stem] [runs] [workers]
#
# State on 2026-10-18: `envs` and `dataset` were run (vendored checkouts,
# synced envs, fetched + frozen task sets). `images` and `validate-gold` were
# NOT run — they pull hundreds of GB and burn hours of CPU; run them before
# the launchers' preflight will pass.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

LIVE_REVISION="3638632e8153a10ca422c1022bed79023084b5c9"      # SWE-bench-Live/MultiLang main, resolved 2026-10-18
REBENCH_REVISION="34d5a58864acf91613740a09ec5d205228dcfa39"   # nebius/SWE-rebench-leaderboard main, resolved 2026-10-18
LIVE_PREPARED="datasets/prepared/swe-bench-live-multilang"
REBENCH_PREPARED="datasets/prepared/swe-rebench-python"

log() { echo "[$(date -u +%H:%M:%S)] $*"; }

vendor() {  # manifest-id
  uv run python - "$1" <<'PY'
import sys
from pathlib import Path
from qeval.external.base import load_external_source_manifest, prepare_external_repository
m = load_external_source_manifest(Path("manifests/benchmark_sources.yaml"), sys.argv[1])
print("vendored", prepare_external_repository(m), "@", m.commit)
PY
}

envs_live() {
  log "== envs live: microsoft/SWE-bench-Live (+ RepoLaunch submodule) + infra/swe_bench_live"
  [ -d .vendor/swe-bench-live/.git ] || vendor swe-bench-live
  if [ ! -f .vendor/swe-bench-live/launch/launch/core/runtime.py ]; then
    # evaluation/evaluation.py imports <cwd>/launch; prepare_external_repository
    # does not initialise submodules. Pin recorded in the manifest entry.
    (cd .vendor/swe-bench-live && git submodule update --init --depth 1 launch \
       && git -C launch checkout -q --detach c4b623d930f3728e5338664bb634021b98492cbf)
  fi
  # The evaluation script writes tmp/ under its own cwd; keep the vendored
  # tree "clean" for prepare_external_repository's dirty-tree refusal.
  grep -qx 'tmp/' .vendor/swe-bench-live/.git/info/exclude 2>/dev/null || echo 'tmp/' >> .vendor/swe-bench-live/.git/info/exclude
  [ -d infra/swe_bench_live/.venv ] || (cd infra/swe_bench_live && uv sync --locked)
  (cd .vendor/swe-bench-live && uv run --project "$(pwd)/../../infra/swe_bench_live" -- python -c "import evaluation.evaluation" ) \
    && log "   swe-bench-live evaluation importable"
}

envs_rebench() {
  log "== envs rebench: SWE-rebench/SWE-bench-fork + infra/swe_rebench"
  [ -d .vendor/swe-rebench-fork/.git ] || vendor swe-rebench-fork
  [ -d infra/swe_rebench/.venv ] || (cd infra/swe_rebench && uv sync --locked)
  uv run --project infra/swe_rebench -- python -m swebench.harness.run_evaluation --help >/dev/null \
    && log "   swe-rebench harness importable"
}

dataset_live() {
  log "== dataset live: ${LIVE_REVISION}"
  if [ -f "${LIVE_PREPARED}/tasks.jsonl" ]; then
    log "   have ${LIVE_PREPARED}/tasks.jsonl ($(wc -l < "${LIVE_PREPARED}/tasks.jsonl") tasks)"
  else
    uv run python scripts/prepare_swe_bench_live.py fetch --revision "${LIVE_REVISION}"
  fi
  uv run python scripts/prepare_swe_bench_live.py freeze
}

dataset_rebench() {
  log "== dataset rebench: ${REBENCH_REVISION}"
  if [ -f "${REBENCH_PREPARED}/tasks.jsonl" ]; then
    log "   have ${REBENCH_PREPARED}/tasks.jsonl ($(wc -l < "${REBENCH_PREPARED}/tasks.jsonl") tasks)"
  else
    uv run python scripts/prepare_swe_rebench.py fetch --revision "${REBENCH_REVISION}"
  fi
  uv run python scripts/prepare_swe_rebench.py freeze
}

images() {  # live|rebench [subset-stem ...]
  local which="$1"; shift
  local prepared script default
  case "${which}" in
    live) prepared="${LIVE_PREPARED}"; script=scripts/prepare_swe_bench_live.py; default=post_release_all ;;
    rebench) prepared="${REBENCH_PREPARED}"; script=scripts/prepare_swe_rebench.py; default=post_release ;;
    *) echo "images: live|rebench" >&2; exit 2 ;;
  esac
  local subsets=("$@"); [ ${#subsets[@]} -eq 0 ] && subsets=("${default}")
  for s in "${subsets[@]}"; do
    log "== images ${which}: ${s} (digest-pinned, resumable; sizes recorded in prepare_manifest.json)"
    uv run python "${script}" pull-images --subset "${prepared}/subsets/${s}.json"
  done
}

validate_gold() {  # live|rebench [subset-stem] [runs] [workers]
  local which="$1"; local subset="${2:-}"; local runs="${3:-3}"; local workers="${4:-4}"
  case "${which}" in
    live) [ -n "${subset}" ] || subset=post_release_all
      log "== validate-gold live: ${subset} x${runs} (workers ${workers}; ~4 CPU / 16 GB per container; C++ repos may need more)"
      uv run python scripts/prepare_swe_bench_live.py validate-gold \
        --subset "${LIVE_PREPARED}/subsets/${subset}.json" --runs "${runs}" --workers "${workers}" ;;
    rebench) [ -n "${subset}" ] || subset=post_release
      log "== validate-gold rebench: ${subset} x${runs} (workers ${workers})"
      uv run python scripts/prepare_swe_rebench.py validate-gold \
        --subset "${REBENCH_PREPARED}/subsets/${subset}.json" --runs "${runs}" --workers "${workers}" ;;
    *) echo "validate-gold: live|rebench" >&2; exit 2 ;;
  esac
}

STEP="${1:-}"; shift || true
WHICH="${1:-all}"
case "${STEP}" in
  envs)
    [ "${WHICH}" != rebench ] && envs_live
    [ "${WHICH}" != live ] && envs_rebench ;;
  dataset)
    [ "${WHICH}" != rebench ] && dataset_live
    [ "${WHICH}" != live ] && dataset_rebench ;;
  images) shift || true; images "${WHICH}" "$@" ;;
  validate-gold) shift || true; validate_gold "${WHICH}" "$@" ;;
  *) echo "usage: $0 envs|dataset [live|rebench|all] | images live|rebench [subset...] | validate-gold live|rebench [subset] [runs] [workers]" >&2; exit 2 ;;
esac
log "done: ${STEP} ${WHICH}"
