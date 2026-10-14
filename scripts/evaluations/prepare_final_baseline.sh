#!/usr/bin/env bash
# One-time acquisition + build steps for the FINAL SWE-bench Verified baseline
# on this host (sirius). Every step here is expensive, network-bound, or both,
# and NONE of it is triggered by the harness itself (AGENTS.md: weights,
# engine builds and environment syncs are explicit, user-authorised actions).
# Each step is idempotent and gated — re-running skips what is already done.
#
#   ./scripts/evaluations/prepare_final_baseline.sh            # everything
#   ./scripts/evaluations/prepare_final_baseline.sh envs       # just one step
#   steps: envs | weights [bf16|q8|q4km|iq2m ...] | engine | dataset | shards | images [shard_ids...]
#
# What it does NOT do: start an engine or run an evaluation. That is
# run_final_swebench_verified.sh, which preflights everything prepared here.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

MODEL_ROOT="${QEVAL_MODEL_ROOT:-models}"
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

# rung -> "hf_repo revision subdir(or -) file manifest_config"
declare -A WEIGHTS=(
  [bf16]="unsloth/Qwen3.6-27B-GGUF 82d411acf4a06cfb8d9b073a5211bf410bfc29bf BF16 Qwen3.6-27B-BF16-00001-of-00002.gguf,Qwen3.6-27B-BF16-00002-of-00002.gguf qwen36-27b-gguf-bf16 configs/models/qwen36-27b-gguf-bf16.yaml"
  [q8]="unsloth/Qwen3.6-27B-GGUF 82d411acf4a06cfb8d9b073a5211bf410bfc29bf - Qwen3.6-27B-Q8_0.gguf qwen36-27b-gguf-q8-0 configs/models/qwen36-27b-gguf-q8-0.yaml"
  [q4km]="bartowski/Qwen_Qwen3.6-27B-GGUF 4612927928b49982f8319dc3e2e6f62b9b73b192 - Qwen_Qwen3.6-27B-Q4_K_M.gguf qwen36-27b-gguf-q4-k-m configs/models/qwen36-27b-gguf-q4-k-m.yaml"
  [iq2m]="bartowski/Qwen_Qwen3.6-27B-GGUF 4612927928b49982f8319dc3e2e6f62b9b73b192 - Qwen_Qwen3.6-27B-IQ2_M.gguf qwen36-27b-gguf-iq2-m configs/models/qwen36-27b-gguf-iq2-m.yaml"
)

step_weights() {
  # `weights [rung...]` — default bf16. Repos/revisions/paths are the pins in
  # configs/models/*.yaml; every file is hash-verified afterwards.
  local rungs=("$@"); [ ${#rungs[@]} -eq 0 ] && rungs=(bf16)
  for rung in "${rungs[@]}"; do
    [ -n "${WEIGHTS[$rung]:-}" ] || { echo "unknown rung: ${rung} (bf16|q8|q4km|iq2m)" >&2; exit 2; }
    read -r repo rev subdir files dirname config <<< "${WEIGHTS[$rung]}"
    local dest="${MODEL_ROOT}/${dirname}"
    log "== weights: ${rung} from ${repo}@${rev:0:8} -> ${dest}"
    mkdir -p "${dest}"
    IFS=',' read -r -a flist <<< "${files}"
    for f in "${flist[@]}"; do
      local rel="${f}"; [ "${subdir}" != "-" ] && rel="${subdir}/${f}"
      if [ -f "${dest}/${rel}" ]; then log "   have ${rel}"; continue; fi
      # `uv run hf`: huggingface_hub >=1.0 ships `hf` (huggingface-cli is gone).
      uv run hf download "${repo}" "${rel}" --revision "${rev}" --local-dir "${dest}"
    done
    QEVAL_MODEL_ROOT="${MODEL_ROOT}" uv run qeval model verify --config "${config}"
  done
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
  weights) step_weights "$@" ;;
  engine) step_engine ;;
  dataset) step_dataset ;;
  shards) step_shards ;;
  images) step_images "$@" ;;
  *) echo "unknown step: ${STEP}" >&2; exit 2 ;;
esac
log "done: ${STEP}"
