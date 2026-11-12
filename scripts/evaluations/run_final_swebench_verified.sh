#!/usr/bin/env bash
# FINAL SWE-bench Verified baseline: BF16 GGUF, official coding preset,
# mini-SWE-agent, on two GPUs, THREE SEEDS, one committed shard at a time.
# Shards pool into one board per seed via the `subset` condition; seeds are
# independent boards (sampling_seed is a condition dimension and select_cells
# requires a seed filter, so they cannot pool by accident) — report them as
# mean and spread, never pooled (journal 08-19 §1, 10-08 §2).
#
#   ./scripts/evaluations/run_final_swebench_verified.sh --dry-run        # preflight only, print the plan
#   ./scripts/evaluations/run_final_swebench_verified.sh                  # seeds 42,43,44 x all 10 shards
#   ./scripts/evaluations/run_final_swebench_verified.sh 00 01            # just these shards (all seeds)
#   QEVAL_FINAL_SEEDS=42 ./scripts/evaluations/run_final_swebench_verified.sh 00   # one seed, one shard
#
# Order: every shard of the first seed before any shard of the next, so a
# complete seed-42 board exists as early as possible.
#
# Environment knobs (all optional):
#   QEVAL_FINAL_EXPERIMENT="${QEVAL_FINAL_EXPERIMENT:-configs/experiments/final_bf16_llama_cpp.yaml}"
#                             the rung to run. The quant rungs
#                             (final_{q8,q4km,iq2m}_llama_cpp.yaml) fit one
#                             48 GB card each, so they can run in parallel on
#                             different GPUs/ports (run_final_quant_rungs.sh).
#   QEVAL_FINAL_SEEDS="42 43 44"  sampling seeds, each a separate board. Set via
#                             `--set generation.seed=N` exactly as the 08-19
#                             seed-43 replication was; the experiment config's
#                             own seed (42) is the base. The seed now reaches
#                             mini per call (sampler forwarding, 10-08) — the
#                             archived agent boards were effectively unseeded.
#   QEVAL_FINAL_GPUS=4,5      nvidia-smi indices. Translated to UUIDs before
#                             export: on this box CUDA's default device order
#                             (fastest-first) does NOT match nvidia-smi — the
#                             two Ada cards are CUDA 0/1 while nvidia-smi calls
#                             them 1/2 — so an index-based CUDA_VISIBLE_DEVICES
#                             can land on the wrong card. UUIDs cannot.
#   QEVAL_FINAL_PORT=8281     llama-server port (managed launch, per shard).
#   QEVAL_ALLOW_SHARED_GPU=1  proceed on a GPU with a foreign compute process
#                             (timing contaminated; accuracy unaffected).
#   QEVAL_FINAL_HARNESS=configs/harnesses/mini_swe_agent_swebench.yaml
#                             the harness profile. A different file is a
#                             different harness_profile condition (e.g. the
#                             raised-wall sensitivity profile).
#   QEVAL_FINAL_SUBSET_TEMPLATE=  when set, shard arguments are ignored and
#                             each seed runs ONE id-list: the template with
#                             `{seed}` substituted, e.g.
#                             datasets/.../subsets/wallcut/final-bf16-seed{seed}.json
#                             (the wall-cut tasks of that seed's own board).
#   QEVAL_FINAL_LABEL=        suffix for the master log / per-run logs / sentry
#                             file, so a sensitivity cell of a rung never
#                             appends to that rung's main-board logs.
#   QEVAL_FINAL_PREPARED=datasets/prepared/swe-bench-verified
#                             the prepared task set (benchmark id = its
#                             directory name). The post-release cells
#                             (journal 10-18) point this at
#                             datasets/prepared/swe-bench-live-multilang or
#                             datasets/prepared/swe-rebench-python and name
#                             their id-lists as arguments: an argument is a
#                             two-digit shard index (shard_NN.json) or the
#                             stem of any committed list under <prepared>/
#                             subsets/ (post_release_rust, ...). The scoring
#                             env of each validator kind the task file uses is
#                             preflighted too. Wrappers:
#                             run_final_swe_bench_live.sh, run_final_swe_rebench.sh.
#
# Preflight fails closed on anything that would otherwise produce the
# plausible-zeros shape this project has hit four times: missing weights,
# unbuilt engine, unsynced envs, a shard whose images are not local or not
# digest-pinned, a busy port, a busy GPU. Nothing here downloads or builds —
# that is prepare_final_baseline.sh, run deliberately beforehand.
set -uo pipefail   # NOT -e: one failing shard must not kill the board
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PATH=/usr/local/cuda/bin:$PATH

GPUS="${QEVAL_FINAL_GPUS:-4,5}"
PORT="${QEVAL_FINAL_PORT:-8281}"
read -r -a SEEDS <<< "${QEVAL_FINAL_SEEDS:-42 43 44}"
EXPERIMENT="${QEVAL_FINAL_EXPERIMENT:-configs/experiments/final_bf16_llama_cpp.yaml}"
HARNESS="${QEVAL_FINAL_HARNESS:-configs/harnesses/mini_swe_agent_swebench.yaml}"
SUBSET_TEMPLATE="${QEVAL_FINAL_SUBSET_TEMPLATE:-}"
LABEL="${QEVAL_FINAL_LABEL:-}"
PREPARED="${QEVAL_FINAL_PREPARED:-datasets/prepared/swe-bench-verified}"
TASKS="${PREPARED}/tasks.jsonl"
MODEL_ROOT="${QEVAL_MODEL_ROOT:-models}"
LOG_DIR=runs/campaign-logs
# Per-rung log/sentry names, from the experiment's own name, so parallel rungs
# never write into each other's logs.
RUNG="$(grep -E '^  name:' "${EXPERIMENT}" 2>/dev/null | head -1 | awk '{print $2}')"
RUNG="${RUNG:-unknown-rung}${LABEL:+-${LABEL}}"
SENTRY_OUT="runs/setup-logs/gpu_sentry_${RUNG}.jsonl"
SERVER=.vendor/llama.cpp/build-cuda/bin/llama-server

DRY_RUN=0
SHARDS=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    *) SHARDS+=("$arg") ;;
  esac
done
if [ -n "${SUBSET_TEMPLATE}" ]; then
  SHARDS=(subset)   # one id-list per seed; the shard loop runs once
elif [ ${#SHARDS[@]} -eq 0 ]; then
  if [ -f "${PREPARED}/subsets/shard_00.json" ]; then
    SHARDS=($(seq -f "%02g" 0 9))
  else
    echo "REFUSING: ${PREPARED} has no shard_*.json — name its id-lists (subsets/<name>.json) as arguments" >&2
    exit 3
  fi
fi
# An argument is a two-digit shard index (shard_NN.json, the Verified board)
# or the stem of any committed id-list under ${PREPARED}/subsets/.
subset_name() { if [[ "$1" =~ ^[0-9][0-9]$ ]]; then echo "shard_$1"; else echo "$1"; fi; }
# The id-list a (seed, shard) pair runs, and a short tag for its log name.
subset_file() {  # seed shard
  if [ -n "${SUBSET_TEMPLATE}" ]; then echo "${SUBSET_TEMPLATE//\{seed\}/$1}"; else echo "${PREPARED}/subsets/$(subset_name "$2").json"; fi
}
subset_tag() {   # seed shard
  if [ -n "${SUBSET_TEMPLATE}" ]; then basename "$(subset_file "$1" "$2")" .json; else subset_name "$2"; fi
}

mkdir -p "${LOG_DIR}" "$(dirname "${SENTRY_OUT}")"
MASTER_LOG="${LOG_DIR}/${RUNG}.log"
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "${MASTER_LOG}"; }
fail() { log "REFUSING: $*"; exit 3; }

log "final board $(basename "${PREPARED}") ${RUNG}: experiment ${EXPERIMENT}, harness ${HARNESS}, seeds ${SEEDS[*]} x id-lists ${SHARDS[*]}${SUBSET_TEMPLATE:+ (subset template ${SUBSET_TEMPLATE})} on nvidia-smi GPUs ${GPUS}, port ${PORT}, dry_run=${DRY_RUN}"
for seed in "${SEEDS[@]}"; do
  [[ "$seed" =~ ^[0-9]+$ ]] || fail "QEVAL_FINAL_SEEDS must be integers, got '${seed}'"
done

# --- preflight: artefacts that must already exist ---------------------------- #
[ -f "${EXPERIMENT}" ] || fail "experiment config missing: ${EXPERIMENT}"
[ -f "${HARNESS}" ]    || fail "harness config missing: ${HARNESS}"
[ -x "${SERVER}" ]     || fail "llama-server not built at ${SERVER} (prepare_final_baseline.sh engine)"
[ -f "${TASKS}" ]      || fail "${TASKS} missing (prepare_final_baseline.sh dataset)"
[ -f "${PREPARED}/instances.jsonl" ] || fail "${PREPARED}/instances.jsonl missing (dataset)"
for d in infra/mini_swe_agent infra/swe_bench infra/task_validator; do
  [ -d "${d}/.venv" ] || fail "${d}/.venv not synced (prepare_final_baseline.sh envs)"
done
[ -d .vendor/mini-swe-agent/.git ] || fail ".vendor/mini-swe-agent not vendored (envs)"
[ -d .vendor/swe-bench/.git ]      || fail ".vendor/swe-bench not vendored (envs)"
# Scoring env + vendored harness for every validator kind the task file uses
# (the post-release cells score through other harnesses, journal 10-18): a
# missing one must refuse here, not surface as a rung of unscored tasks.
for kind in $(uv run python -c "import json,sys; print(' '.join(sorted({str(json.loads(l)['metadata'].get('validator','')) for l in open(sys.argv[1]) if l.strip()})))" "${TASKS}"); do
  case "$kind" in
    swe-bench-live)
      [ -d infra/swe_bench_live/.venv ] || fail "infra/swe_bench_live/.venv not synced (prepare_final_live_cells.sh envs live)"
      [ -f .vendor/swe-bench-live/launch/launch/core/runtime.py ] || fail ".vendor/swe-bench-live (+ launch submodule) not vendored (prepare_final_live_cells.sh envs live)" ;;
    swe-rebench)
      [ -d infra/swe_rebench/.venv ] || fail "infra/swe_rebench/.venv not synced (prepare_final_live_cells.sh envs rebench)"
      [ -d .vendor/swe-rebench-fork/.git ] || fail ".vendor/swe-rebench-fork not vendored (prepare_final_live_cells.sh envs rebench)" ;;
  esac
done
for seed in "${SEEDS[@]}"; do
  for s in "${SHARDS[@]}"; do
    f="$(subset_file "$seed" "$s")"
    [ -f "$f" ] || fail "id-list missing: $f"
  done
done
docker info >/dev/null 2>&1 || fail "docker daemon not reachable from this login (group membership is picked up at login — start a fresh shell)"

# --- preflight: weights verified against the registered manifest ----------- #
MANIFEST_ID="$(grep -E '^  manifest_id:' "${EXPERIMENT}" | head -1 | awk '{print $2}')"
MODEL_CONFIG="$(awk -v id="${MANIFEST_ID}" '$0 ~ "id: "id"$" {getline; print $2}' manifests/models.yaml)"
[ -n "${MODEL_CONFIG}" ] && [ -f "${MODEL_CONFIG}" ] || fail "model manifest for ${MANIFEST_ID} not found in manifests/models.yaml"
if ! QEVAL_MODEL_ROOT="${MODEL_ROOT}" uv run qeval model verify \
      --config "${MODEL_CONFIG}" >>"${MASTER_LOG}" 2>&1; then
  fail "${MANIFEST_ID} weights failed verification under ${MODEL_ROOT} (prepare_final_baseline.sh weights <rung>)"
fi
log "weights verified (${MANIFEST_ID})"

# --- preflight: every image of every requested shard is local AND pinned ---- #
check_images() {
  local subset="$1"
  uv run python - "${TASKS}" "${subset}" <<'PY'
import json, subprocess, sys
tasks_path, subset_path = sys.argv[1], sys.argv[2]
ids = set(json.load(open(subset_path))["ids"])
tasks = [json.loads(l) for l in open(tasks_path) if l.strip()]
problems = []
for t in tasks:
    if t["id"] not in ids:
        continue
    image = t["metadata"]["image"]
    if "@sha256:" not in image:
        problems.append(f"{t['id']}: image not digest-pinned ({image})")
        continue
    r = subprocess.run(["docker", "image", "inspect", image], capture_output=True, text=True)
    if r.returncode != 0:
        problems.append(f"{t['id']}: image not local ({image.split('@')[0]})")
for p in problems:
    print(p)
sys.exit(1 if problems else 0)
PY
}
for seed in "${SEEDS[@]}"; do
  for s in "${SHARDS[@]}"; do
    f="$(subset_file "$seed" "$s")"
    if ! out="$(check_images "$f")"; then
      echo "$out" | sed 's/^/  /' | tee -a "${MASTER_LOG}"
      fail "$(subset_tag "$seed" "$s") has images that are not local/pinned (pull + pin them: prepare_final_baseline.sh images ... for Verified, prepare_final_live_cells.sh images live|rebench for the post-release cells)"
    fi
    log "$(subset_tag "$seed" "$s") ($(python3 -c "import json,sys;print(len(json.load(open(sys.argv[1]))['ids']))" "$f") ids): all images local and digest-pinned"
  done
  [ -n "${SUBSET_TEMPLATE}" ] || break   # shard files do not depend on the seed
done

# --- preflight: port free -------------------------------------------------- #
if ss -ltn 2>/dev/null | grep -q ":${PORT} "; then
  fail "port ${PORT} is already in use — set QEVAL_FINAL_PORT"
fi

# --- preflight: GPUs free; translate nvidia-smi indices -> UUIDs ----------- #
UUIDS=()
IFS=',' read -r -a GPU_IDX <<< "${GPUS}"
for g in "${GPU_IDX[@]}"; do
  uuid="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g="$g" '$1==g {print $2}')"
  [ -n "$uuid" ] || fail "no GPU with nvidia-smi index ${g}"
  used="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g="$g" '$1==g {print $2}')"
  foreign="$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name --format=csv,noheader 2>/dev/null \
             | awk -F',' -v u="$uuid" '$1 ~ u' | grep -v llama-server || true)"
  if [ -n "$foreign" ]; then
    log "GPU ${g} (${uuid}) has a foreign compute process:"; echo "$foreign" | sed 's/^/  /' | tee -a "${MASTER_LOG}"
    [ "${QEVAL_ALLOW_SHARED_GPU:-0}" = "1" ] || fail "GPU ${g} busy; set QEVAL_ALLOW_SHARED_GPU=1 to override (timing will not be clean)"
  fi
  [ "${used:-0}" -lt 1024 ] || log "WARN: GPU ${g} already has ${used} MiB in use"
  UUIDS+=("$uuid")
  log "GPU ${g} -> ${uuid} ($(nvidia-smi --query-gpu=index,name --format=csv,noheader | awk -F', ' -v g="$g" '$1==g {print $2}'))"
done
CUDA_DEVICES="$(IFS=','; echo "${UUIDS[*]}")"

RUN_CMD_BASE=(uv run qeval agent run
  --harness "${HARNESS}"
  --benchmark "${TASKS}"
  --experiment "${EXPERIMENT}"
  --set "engine.endpoint=http://127.0.0.1:${PORT}")

log "preflight OK. env: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${CUDA_DEVICES}"
for seed in "${SEEDS[@]}"; do
  for s in "${SHARDS[@]}"; do
    log "plan: ${RUN_CMD_BASE[*]} --set generation.seed=${seed} --subset-ids-file $(subset_file "$seed" "$s")"
  done
done
log "plan: $(( ${#SEEDS[@]} * ${#SHARDS[@]} )) run dir(s) = ${#SEEDS[@]} seed board(s) x ${#SHARDS[@]} shard(s)"
if [ "${DRY_RUN}" = "1" ]; then
  log "dry run — nothing launched"
  exit 0
fi

# --- run -------------------------------------------------------------------- #
SENTRY_PID=""
cleanup() {
  pkill -f "llama-server.*--port ${PORT}" 2>/dev/null || true
  [ -n "${SENTRY_PID}" ] && kill "${SENTRY_PID}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
./scripts/evaluations/gpu_sentry.sh 10 "${SENTRY_OUT}" 2>/dev/null &
SENTRY_PID=$!

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}"
export QEVAL_MODEL_ROOT="${MODEL_ROOT}"
declare -a RESULTS
for seed in "${SEEDS[@]}"; do
  log "##### seed ${seed} #####"
  for s in "${SHARDS[@]}"; do
    tag="$(subset_tag "$seed" "$s")"
    shard_log="${LOG_DIR}/${RUNG}-seed${seed}-${tag}.log"
    log "=== seed ${seed} ${tag} start -> ${shard_log}"
    start=$(date +%s)
    "${RUN_CMD_BASE[@]}" --set "generation.seed=${seed}" \
      --subset-ids-file "$(subset_file "$seed" "$s")" >>"${shard_log}" 2>&1
    ec=$?
    # exit 1 = some tasks failed/unscored (a normal board outcome); anything else
    # is infrastructure. Both are logged; neither stops the next shard.
    log "=== seed ${seed} ${tag} done exit=${ec} wall=$(( $(date +%s) - start ))s"
    RESULTS+=("seed ${seed} ${tag} exit=${ec}")
    pkill -f "llama-server.*--port ${PORT}" 2>/dev/null || true
    sleep 5
  done
done

log "board complete:"; printf '  %s\n' "${RESULTS[@]}" | tee -a "${MASTER_LOG}"
log "GPU co-residency audit: uv run python scripts/evaluations/audit_gpu_isolation.py --sentry ${SENTRY_OUT} --gpus ${GPUS}"
