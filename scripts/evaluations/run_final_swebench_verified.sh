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
EXPERIMENT=configs/experiments/final_bf16_llama_cpp.yaml
HARNESS=configs/harnesses/mini_swe_agent_swebench.yaml
PREPARED=datasets/prepared/swe-bench-verified
TASKS="${PREPARED}/tasks.jsonl"
MODEL_ROOT="${QEVAL_MODEL_ROOT:-models}"
LOG_DIR=runs/campaign-logs
SENTRY_OUT=runs/setup-logs/gpu_sentry_final_swebench_verified.jsonl
SERVER=.vendor/llama.cpp/build-cuda/bin/llama-server

DRY_RUN=0
SHARDS=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    *) SHARDS+=("$arg") ;;
  esac
done
[ ${#SHARDS[@]} -eq 0 ] && SHARDS=($(seq -f "%02g" 0 9))

mkdir -p "${LOG_DIR}" "$(dirname "${SENTRY_OUT}")"
MASTER_LOG="${LOG_DIR}/final-swebench-verified.log"
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "${MASTER_LOG}"; }
fail() { log "REFUSING: $*"; exit 3; }

log "final SWE-bench Verified baseline: seeds ${SEEDS[*]} x shards ${SHARDS[*]} on nvidia-smi GPUs ${GPUS}, port ${PORT}, dry_run=${DRY_RUN}"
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
for s in "${SHARDS[@]}"; do
  [ -f "${PREPARED}/subsets/shard_${s}.json" ] || fail "shard id-list missing: ${PREPARED}/subsets/shard_${s}.json"
done
docker info >/dev/null 2>&1 || fail "docker daemon not reachable from this login (group membership is picked up at login — start a fresh shell)"

# --- preflight: weights verified against the registered manifest ----------- #
if ! QEVAL_MODEL_ROOT="${MODEL_ROOT}" uv run qeval model verify \
      --config configs/models/qwen36-27b-gguf-bf16.yaml >>"${MASTER_LOG}" 2>&1; then
  fail "BF16 weights failed verification under ${MODEL_ROOT} (prepare_final_baseline.sh weights)"
fi
log "weights verified"

# --- preflight: every image of every requested shard is local AND pinned ---- #
check_images() {
  local shard="$1"
  uv run python - "${TASKS}" "${PREPARED}/subsets/shard_${shard}.json" <<'PY'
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
for s in "${SHARDS[@]}"; do
  if ! out="$(check_images "$s")"; then
    echo "$out" | sed 's/^/  /' | tee -a "${MASTER_LOG}"
    fail "shard_${s} has images that are not local/pinned (prepare_final_baseline.sh images ${s})"
  fi
  log "shard_${s}: all images local and digest-pinned"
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
    log "plan: ${RUN_CMD_BASE[*]} --set generation.seed=${seed} --subset-ids-file ${PREPARED}/subsets/shard_${s}.json"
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
    shard_log="${LOG_DIR}/final-swebench-verified-seed${seed}-shard_${s}.log"
    log "=== seed ${seed} shard_${s} start -> ${shard_log}"
    start=$(date +%s)
    "${RUN_CMD_BASE[@]}" --set "generation.seed=${seed}" \
      --subset-ids-file "${PREPARED}/subsets/shard_${s}.json" >>"${shard_log}" 2>&1
    ec=$?
    # exit 1 = some tasks failed/unscored (a normal board outcome); anything else
    # is infrastructure. Both are logged; neither stops the next shard.
    log "=== seed ${seed} shard_${s} done exit=${ec} wall=$(( $(date +%s) - start ))s"
    RESULTS+=("seed ${seed} shard_${s} exit=${ec}")
    pkill -f "llama-server.*--port ${PORT}" 2>/dev/null || true
    sleep 5
  done
done

log "board complete:"; printf '  %s\n' "${RESULTS[@]}" | tee -a "${MASTER_LOG}"
log "GPU co-residency audit: uv run python scripts/evaluations/audit_gpu_isolation.py --sentry ${SENTRY_OUT} --gpus ${GPUS}"
