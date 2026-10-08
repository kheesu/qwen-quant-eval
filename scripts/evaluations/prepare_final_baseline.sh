#!/usr/bin/env bash
# One-time acquisition + build steps for the FINAL SWE-bench Verified baseline
# on this host (sirius). Every step here is expensive, network-bound, or both,
# and NONE of it is triggered by the harness itself (AGENTS.md: weights,
# engine builds and environment syncs are explicit, user-authorised actions).
# Each step is idempotent and gated — re-running skips what is already done.
#
#   ./scripts/evaluations/prepare_final_baseline.sh            # everything
#   ./scripts/evaluations/prepare_final_baseline.sh envs       # just one step
#   steps: envs | weights | engine | dataset | shards | images [shard_ids...]
#
# What it does NOT do: start an engine or run an evaluation. That is
# run_final_swebench_verified.sh, which preflights everything prepared here.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

MODEL_ROOT="${QEVAL_MODEL_ROOT:-models}"
BF16_DIR="${MODEL_ROOT}/qwen36-27b-gguf-bf16/BF16"
VERIFIED_REVISION="c104f840cc67f8b6eec6f759ebc8b2693d585d4a"   # princeton-nlp/SWE-bench_Verified main, resolved 2026-10-08
PREPARED="datasets/prepared/swe-bench-verified"
SHARD_COUNT=10

log() { echo "[$(date -u +%H:%M:%S)] $*"; }

step_envs() {
  log "== envs: core + mini-SWE-agent + SWE-bench harness + task validator"
  uv sync --locked --all-groups
  if [ ! -d .vendor/mini-swe-agent/.git ]; then
    uv run qeval agent prepare --harness configs/harnesses/mini_swe_agent_swebench.yaml
  fi
  [ -d infra/mini_swe_agent/.venv ] || (cd infra/mini_swe_agent && uv sync --locked)
  if [ ! -d .vendor/swe-bench/.git ]; then
    # Same pinned-clone contract as `qeval agent prepare`, for the scoring harness.
    uv run python - <<'PY'
from pathlib import Path
from qeval.external.base import load_external_source_manifest, prepare_external_repository
m = load_external_source_manifest(Path("manifests/benchmark_sources.yaml"), "swe-bench-lite")
print("vendored", prepare_external_repository(m))
PY
  fi
  [ -d infra/swe_bench/.venv ] || (cd infra/swe_bench && uv sync --locked)
  [ -d infra/task_validator/.venv ] || (cd infra/task_validator && uv sync --locked)
  uv run qeval agent validate --harness configs/harnesses/mini_swe_agent_swebench.yaml || true
}

step_weights() {
  log "== weights: Unsloth BF16 GGUF (2 shards, ~54 GB) -> ${BF16_DIR}"
  mkdir -p "${BF16_DIR}"   # `uv run hf`: huggingface_hub >=1.0 ships `hf` (huggingface-cli is gone); the user-level shim on sirius is broken too
  for shard in 00001 00002; do
    f="Qwen3.6-27B-BF16-${shard}-of-00002.gguf"
    if [ -f "${BF16_DIR}/${f}" ]; then log "   have ${f}"; continue; fi
    uv run hf download unsloth/Qwen3.6-27B-GGUF "BF16/${f}" \
      --revision 82d411acf4a06cfb8d9b073a5211bf410bfc29bf \
      --local-dir "${MODEL_ROOT}/qwen36-27b-gguf-bf16"
  done
  QEVAL_MODEL_ROOT="${MODEL_ROOT}" uv run qeval model verify \
    --config configs/models/qwen36-27b-gguf-bf16.yaml
}

step_engine() {
  log "== engine: llama.cpp CUDA build at the pinned commit"
  if [ -x .vendor/llama.cpp/build-cuda/bin/llama-server ]; then
    log "   have .vendor/llama.cpp/build-cuda/bin/llama-server"
  else
    export PATH=/usr/local/cuda/bin:$PATH
    ./infra/llama_cpp/build_cuda.sh
  fi
  cat .vendor/llama.cpp/build-cuda/build_manifest.json | head -5
}

step_dataset() {
  log "== dataset: SWE-bench Verified @ ${VERIFIED_REVISION}"
  if [ -f "${PREPARED}/tasks.jsonl" ]; then
    log "   have ${PREPARED}/tasks.jsonl ($(wc -l < "${PREPARED}/tasks.jsonl") tasks)"
  else
    uv run python scripts/prepare_swe_bench_lite.py --dataset verified fetch \
      --revision "${VERIFIED_REVISION}"
  fi
}

step_shards() {
  log "== shards: ${SHARD_COUNT} committed id-lists"
  if [ -f "${PREPARED}/subsets/shard_00.json" ]; then
    log "   have ${PREPARED}/subsets/shard_*.json"
  else
    uv run python scripts/prepare_swe_bench_lite.py --dataset verified shard --count "${SHARD_COUNT}"
  fi
}

step_images() {
  # Images are ~1-3 GB compressed each (sampled 2026-10-08), so the full board
  # is on the order of 0.6-1.5 TB; docker's root is /scratch (6.3 TB free).
  # Pull per shard so a partial pull is still a runnable shard.
  local shards=("$@")
  [ ${#shards[@]} -eq 0 ] && shards=($(seq -f "%02g" 0 $((SHARD_COUNT - 1))))
  for s in "${shards[@]}"; do
    log "== images: shard_${s}"
    uv run python scripts/prepare_swe_bench_lite.py --dataset verified pull-images \
      --subset "${PREPARED}/subsets/shard_${s}.json"
  done
}

STEP="${1:-all}"; shift || true
case "${STEP}" in
  all) step_envs; step_dataset; step_shards; step_weights; step_engine; step_images ;;
  envs) step_envs ;;
  weights) step_weights ;;
  engine) step_engine ;;
  dataset) step_dataset ;;
  shards) step_shards ;;
  images) step_images "$@" ;;
  *) echo "unknown step: ${STEP}" >&2; exit 2 ;;
esac
log "done: ${STEP}"
