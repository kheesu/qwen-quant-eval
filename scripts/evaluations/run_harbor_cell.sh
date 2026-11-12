#!/usr/bin/env bash
# Harbor cell for one experiment (rung) on GPUs pinned by UUID: the Harbor
# sibling of run_final_swebench_verified.sh. Same preflight style, same run
# machinery (`qeval agent run`), different harness (harbor-mini-swe-agent) and
# a Harbor-format task set (SWE-rebench-07-2026 or DeepSWE 1.1).
#
#   ./scripts/evaluations/run_harbor_cell.sh --dry-run              # preflight only, print the plan
#   ./scripts/evaluations/run_harbor_cell.sh                        # seeds 42,43,44 x subset `all`
#   ./scripts/evaluations/run_harbor_cell.sh lang_python lang_go    # these committed subsets
#   QEVAL_HARBOR_SLUG=deep-swe-1-1 QEVAL_HARBOR_SEEDS=42 ./scripts/evaluations/run_harbor_cell.sh lang_python
#
# Environment knobs (all optional):
#   QEVAL_HARBOR_SLUG=swe-rebench-07-2026   prepared dir under datasets/prepared/harbor/ (= benchmark id)
#   QEVAL_HARBOR_EXPERIMENT=configs/experiments/final_bf16_llama_cpp.yaml   the rung
#   QEVAL_HARBOR_HARNESS=configs/harnesses/harbor_mini_swe_agent.yaml       the harness profile
#   QEVAL_HARBOR_SEEDS="42 43 44"           sampling seeds, each an independent board (--set generation.seed=N)
#   QEVAL_HARBOR_GPUS=4,5                   nvidia-smi indices, translated to UUIDs (journal 10-08)
#   QEVAL_HARBOR_PORT=8281                  llama-server port (managed launch)
#   QEVAL_HARBOR_BIND=0.0.0.0               llama-server bind address. MUST NOT be loopback: the agent
#                                           runs inside the task container, where 127.0.0.1 is the
#                                           container. 0.0.0.0 exposes the port on every interface of
#                                           this host; the docker bridge IP (see MODEL_HOST) is tighter.
#   QEVAL_HARBOR_MODEL_HOST=<auto>          host the CONTAINER dials. Default: the docker bridge
#                                           gateway (`docker network inspect bridge`), e.g. 172.17.0.1,
#                                           which the egress allowlist (DeepSWE's no-network agent
#                                           phase) can hold as an IP. Exported as QEVAL_HARBOR_MODEL_HOST
#                                           for the adapter and recorded in every task's harbor_job.yaml.
#   QEVAL_ALLOW_SHARED_GPU=1                proceed on a GPU with a foreign compute process
#   QEVAL_HARBOR_LABEL=                     suffix for log / sentry names
#
# Preflight fails closed on: missing configs/engine/envs/dataset, a subset
# whose task dirs or images are not local, a loopback bind, a busy port or
# GPU, unverified weights, a Harbor version that is not the pin. Nothing here
# downloads, builds or pulls — that is scripts/prepare_harbor_dataset.py and
# prepare_final_baseline.sh, run deliberately beforehand.
set -uo pipefail   # NOT -e: one failing subset must not kill the board
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PATH=/usr/local/cuda/bin:$PATH

SLUG="${QEVAL_HARBOR_SLUG:-swe-rebench-07-2026}"
GPUS="${QEVAL_HARBOR_GPUS:-4,5}"
PORT="${QEVAL_HARBOR_PORT:-8281}"
BIND="${QEVAL_HARBOR_BIND:-0.0.0.0}"
read -r -a SEEDS <<< "${QEVAL_HARBOR_SEEDS:-42 43 44}"
EXPERIMENT="${QEVAL_HARBOR_EXPERIMENT:-configs/experiments/final_bf16_llama_cpp.yaml}"
HARNESS="${QEVAL_HARBOR_HARNESS:-configs/harnesses/harbor_mini_swe_agent.yaml}"
LABEL="${QEVAL_HARBOR_LABEL:-}"
PREPARED="datasets/prepared/harbor/${SLUG}"
TASKS="${PREPARED}/tasks.jsonl"
MANIFEST="${PREPARED}/prepare_manifest.json"
MODEL_ROOT="${QEVAL_MODEL_ROOT:-models}"
LOG_DIR=runs/campaign-logs
HARBOR_PIN="$(sed -n 's/.*"harbor==\([^"]*\)".*/\1/p' infra/harbor/pyproject.toml | head -1)"
RUNG="$(grep -E '^  name:' "${EXPERIMENT}" 2>/dev/null | head -1 | awk '{print $2}')"
RUNG="harbor-${SLUG}-${RUNG:-unknown-rung}${LABEL:+-${LABEL}}"
SENTRY_OUT="runs/setup-logs/gpu_sentry_${RUNG}.jsonl"
SERVER=.vendor/llama.cpp/build-cuda/bin/llama-server

DRY_RUN=0
SUBSETS=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    *) SUBSETS+=("$arg") ;;
  esac
done
[ ${#SUBSETS[@]} -eq 0 ] && SUBSETS=(all)

mkdir -p "${LOG_DIR}" "$(dirname "${SENTRY_OUT}")"
MASTER_LOG="${LOG_DIR}/${RUNG}.log"
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "${MASTER_LOG}"; }
fail() { log "REFUSING: $*"; exit 3; }

log "Harbor cell ${RUNG}: experiment ${EXPERIMENT}, harness ${HARNESS}, seeds ${SEEDS[*]} x subsets ${SUBSETS[*]} on nvidia-smi GPUs ${GPUS}, bind ${BIND}:${PORT}, dry_run=${DRY_RUN}"
for seed in "${SEEDS[@]}"; do
  [[ "$seed" =~ ^[0-9]+$ ]] || fail "QEVAL_HARBOR_SEEDS must be integers, got '${seed}'"
done

# --- preflight: artefacts that must already exist ---------------------------- #
[ -f "${EXPERIMENT}" ] || fail "experiment config missing: ${EXPERIMENT}"
[ -f "${HARNESS}" ]    || fail "harness config missing: ${HARNESS}"
grep -q "harbor:HarborHarness" "${HARNESS}" || fail "${HARNESS} is not a Harbor harness profile"
[ -x "${SERVER}" ]     || fail "llama-server not built at ${SERVER} (prepare_final_baseline.sh engine)"
[ -f "${TASKS}" ]      || fail "${TASKS} missing (scripts/prepare_harbor_dataset.py build)"
[ -f "${MANIFEST}" ]   || fail "${MANIFEST} missing (scripts/prepare_harbor_dataset.py build)"
[ -d infra/harbor/.venv ] || fail "infra/harbor/.venv not synced (cd infra/harbor && uv sync --locked)"
[ -n "${HARBOR_PIN}" ] || fail "no harbor== pin in infra/harbor/pyproject.toml"
for seed in "${SEEDS[@]}"; do :; done
for s in "${SUBSETS[@]}"; do
  [ -f "${PREPARED}/subsets/${s}.json" ] || fail "id-list missing: ${PREPARED}/subsets/${s}.json"
done
docker info >/dev/null 2>&1 || fail "docker daemon not reachable from this login (group membership is picked up at login — start a fresh shell)"
HAVE="$(uv run --project infra/harbor harbor --version 2>/dev/null | tail -1 | tr -d '[:space:]')"
[ "${HAVE}" = "${HARBOR_PIN}" ] || fail "infra/harbor runs harbor ${HAVE:-<none>}, pin is ${HARBOR_PIN} (uv sync --locked)"
log "harbor ${HAVE} (pinned)"

# --- preflight: bind address + container-facing host ------------------------ #
case "${BIND}" in
  127.0.0.1|localhost|::1) fail "QEVAL_HARBOR_BIND=${BIND} is loopback; the task container cannot reach it" ;;
esac
MODEL_HOST="${QEVAL_HARBOR_MODEL_HOST:-}"
if [ -z "${MODEL_HOST}" ]; then
  MODEL_HOST="$(docker network inspect bridge -f '{{(index .IPAM.Config 0).Gateway}}' 2>/dev/null || true)"
  [ -n "${MODEL_HOST}" ] || fail "could not determine the docker bridge gateway; set QEVAL_HARBOR_MODEL_HOST"
fi
log "container-facing model host: ${MODEL_HOST} (engine binds ${BIND}:${PORT})"
if [ "${BIND}" != "0.0.0.0" ] && [ "${BIND}" != "${MODEL_HOST}" ]; then
  fail "engine binds ${BIND} but containers will dial ${MODEL_HOST}; set QEVAL_HARBOR_BIND=0.0.0.0 or QEVAL_HARBOR_MODEL_HOST=${BIND}"
fi

# --- preflight: weights verified against the registered manifest ----------- #
MANIFEST_ID="$(grep -E '^  manifest_id:' "${EXPERIMENT}" | head -1 | awk '{print $2}')"
MODEL_CONFIG="$(awk -v id="${MANIFEST_ID}" '$0 ~ "id: "id"$" {getline; print $2}' manifests/models.yaml)"
[ -n "${MODEL_CONFIG}" ] && [ -f "${MODEL_CONFIG}" ] || fail "model manifest for ${MANIFEST_ID} not found in manifests/models.yaml"
if ! QEVAL_MODEL_ROOT="${MODEL_ROOT}" uv run qeval model verify \
      --config "${MODEL_CONFIG}" >>"${MASTER_LOG}" 2>&1; then
  fail "${MANIFEST_ID} weights failed verification under ${MODEL_ROOT} (prepare_final_baseline.sh weights <rung>)"
fi
log "weights verified (${MANIFEST_ID})"

# --- preflight: every task of every subset has its dir and its image local -- #
# Harbor builds swe-rebench images from a Dockerfile (FROM swerebenchv2/...)
# and runs DeepSWE's prebuilt images directly; either way the referenced image
# must already be in the local store (`docker image inspect`), because a
# BuildKit-side pull mid-run is a silent multi-GB download and leaves nothing
# `docker images` can audit. prepare_harbor_dataset.py pull-images does that
# and records the digests in the manifest; digests are reported, not required
# (Harbor references the tag, see journal 10-18).
check_subset() {
  local subset="$1"
  uv run python - "${TASKS}" "${subset}" "${MANIFEST}" <<'PY'
import json, subprocess, sys
tasks_path, subset_path, manifest_path = sys.argv[1:4]
ids = set(json.load(open(subset_path))["ids"])
digests = json.load(open(manifest_path)).get("image_digests") or {}
tasks = [json.loads(l) for l in open(tasks_path) if l.strip()]
problems, unpinned, seen = [], 0, 0
for t in tasks:
    if t["id"] not in ids:
        continue
    seen += 1
    md = t["metadata"]
    import os
    if not os.path.exists(os.path.join(md["harbor_task_dir"], "task.toml")):
        problems.append(f"{t['id']}: task dir missing ({md['harbor_task_dir']})")
        continue
    image = md.get("image")
    if not image:
        problems.append(f"{t['id']}: no image recorded")
        continue
    r = subprocess.run(["docker", "image", "inspect", image], capture_output=True, text=True)
    if r.returncode != 0:
        problems.append(f"{t['id']}: image not local ({image})")
    if image not in digests:
        unpinned += 1
missing = ids - {t["id"] for t in tasks}
for m in sorted(missing):
    problems.append(f"{m}: id not in tasks.jsonl")
for p in problems:
    print(p)
print(f"# {seen} task(s), {unpinned} image(s) without a recorded digest")
sys.exit(1 if problems else 0)
PY
}
for s in "${SUBSETS[@]}"; do
  if ! out="$(check_subset "${PREPARED}/subsets/${s}.json")"; then
    echo "$out" | sed 's/^/  /' | tee -a "${MASTER_LOG}"
    fail "subset ${s} has tasks whose dir or image is not local (prepare_harbor_dataset.py download / pull-images)"
  fi
  log "subset ${s}: all task dirs and images local ($(echo "$out" | tail -1 | sed 's/^# //'))"
done

# --- preflight: port free -------------------------------------------------- #
if ss -ltn 2>/dev/null | grep -q ":${PORT} "; then
  fail "port ${PORT} is already in use — set QEVAL_HARBOR_PORT"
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
  --set "engine.endpoint=http://${BIND}:${PORT}")

log "preflight OK. env: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${CUDA_DEVICES} QEVAL_HARBOR_MODEL_HOST=${MODEL_HOST}"
for seed in "${SEEDS[@]}"; do
  for s in "${SUBSETS[@]}"; do
    log "plan: ${RUN_CMD_BASE[*]} --set generation.seed=${seed} --subset-ids-file ${PREPARED}/subsets/${s}.json"
  done
done
log "plan: $(( ${#SEEDS[@]} * ${#SUBSETS[@]} )) run dir(s) = ${#SEEDS[@]} seed board(s) x ${#SUBSETS[@]} subset(s); benchmark id ${SLUG}, harness harbor-mini-swe-agent"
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
export QEVAL_HARBOR_MODEL_HOST="${MODEL_HOST}"
declare -a RESULTS
for seed in "${SEEDS[@]}"; do
  log "##### seed ${seed} #####"
  for s in "${SUBSETS[@]}"; do
    run_log="${LOG_DIR}/${RUNG}-seed${seed}-${s}.log"
    log "=== seed ${seed} ${s} start -> ${run_log}"
    start=$(date +%s)
    "${RUN_CMD_BASE[@]}" --set "generation.seed=${seed}" \
      --subset-ids-file "${PREPARED}/subsets/${s}.json" >>"${run_log}" 2>&1
    ec=$?
    log "=== seed ${seed} ${s} done exit=${ec} wall=$(( $(date +%s) - start ))s"
    RESULTS+=("seed ${seed} ${s} exit=${ec}")
    pkill -f "llama-server.*--port ${PORT}" 2>/dev/null || true
    sleep 5
  done
done

log "cell complete:"; printf '  %s\n' "${RESULTS[@]}" | tee -a "${MASTER_LOG}"
log "GPU co-residency audit: uv run python scripts/evaluations/audit_gpu_isolation.py --sentry ${SENTRY_OUT} --gpus ${GPUS}"
