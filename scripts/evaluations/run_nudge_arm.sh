#!/usr/bin/env bash
# Experiment 2: the commit-nudge intervention arm of the SWE-bench Verified
# board. One seed per invocation, one GPU, so seeds can run in parallel or in
# sequence depending on how much load this host can take.
#
#   QEVAL_NUDGE_SEED=42 QEVAL_NUDGE_GPU=0 QEVAL_NUDGE_PORT=8290 \
#     ./scripts/evaluations/run_nudge_arm.sh
#
# The control is the existing IQ2_M board cell for the same seed and shard:
# same harness code (git diff is empty on the agent path since the commit it
# ran at), same llama.cpp build, same digest-pinned images, same dataset bytes.
# The only difference is prompt_variant commit-nudge-v1, which the recorded
# harness_profile names so this can never be selected as a board cell.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PATH="$HOME/.local/bin:$PATH"

SEED="${QEVAL_NUDGE_SEED:-42}"
GPU="${QEVAL_NUDGE_GPU:-0}"
PORT="${QEVAL_NUDGE_PORT:-8290}"
SHARD="${QEVAL_NUDGE_SHARD:-00}"
PREPARED=datasets/prepared/swe-bench-verified
HARNESS=configs/harnesses/mini_swe_agent_swebench_nudge.yaml
EXPERIMENT=configs/experiments/final_iq2m_llama_cpp.yaml
LOG_DIR=runs/campaign-logs
MIN_AVAIL_KB=20971520   # 20 GiB, the 2026-11-09 start gate

# Host protection, not part of the condition (see _container_limits_from_env).
export QEVAL_AGENT_CONTAINER_LIMITS="${QEVAL_AGENT_CONTAINER_LIMITS:---memory=32g --memory-swap=32g --pids-limit=4096 --cpu-shares=50}"
export QEVAL_MODEL_ROOT="${QEVAL_MODEL_ROOT:-/mnt/dsc_capstone_shared/team3/models}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU}"

mkdir -p "${LOG_DIR}"
LOG="${LOG_DIR}/nudge-arm-seed${SEED}-shard_${SHARD}.log"
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "${LOG}"; }
fail() { log "REFUSING: $*"; exit 3; }

[[ "${SEED}" =~ ^[0-9]+$ ]] || fail "seed must be an integer, got '${SEED}'"

# --- preflight ------------------------------------------------------------- #
avail=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
[ "${avail}" -ge "${MIN_AVAIL_KB}" ] || fail "MemAvailable $((avail/1048576)) GiB < 20 GiB start gate"
docker info >/dev/null 2>&1 || fail "docker daemon not reachable from this login"
[ -f "${PREPARED}/tasks.jsonl" ] || fail "missing ${PREPARED}/tasks.jsonl"

# dataset bytes identical to the board's, by the committed manifest
python3 - <<'PY' || exit 3
import hashlib
import json
import sys

root = "datasets/prepared/swe-bench-verified"
m = json.load(open(f"{root}/prepare_manifest.json"))
bad = []
for name, key in (("instances.jsonl", "instances_sha256"), ("tasks.jsonl", "tasks_sha256")):
    h = hashlib.sha256(open(f"{root}/{name}", "rb").read()).hexdigest()
    if h != m[key]:
        bad.append(f"{name}: {h[:12]} != manifest {m[key][:12]}")
for b in bad:
    print(f"REFUSING: {b}")
sys.exit(1 if bad else 0)
PY
log "dataset hashes match the committed manifest"

QEVAL_MODEL_ROOT="${QEVAL_MODEL_ROOT}" uv run qeval model verify \
  --config configs/models/qwen36-27b-gguf-iq2-m.yaml >>"${LOG}" 2>&1 \
  || fail "IQ2_M weights failed verification"
log "weights verified"

# every image of this shard local AND digest-pinned
uv run python - "${PREPARED}/tasks.jsonl" "${PREPARED}/subsets/shard_${SHARD}.json" <<'PY' || exit 3
import json
import subprocess
import sys

tasks_path, subset_path = sys.argv[1], sys.argv[2]
ids = set(json.load(open(subset_path))["ids"])
problems = []
for line in open(tasks_path):
    if not line.strip():
        continue
    t = json.loads(line)
    if t["id"] not in ids:
        continue
    image = t["metadata"]["image"]
    if "@sha256:" not in image:
        problems.append(f"{t['id']}: image not digest-pinned ({image})")
        continue
    if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode:
        problems.append(f"{t['id']}: image not local ({image.split('@')[0]})")
for p in problems:
    print(f"REFUSING: {p}")
sys.exit(1 if problems else 0)
PY
log "all shard_${SHARD} images local and digest-pinned"

log "launch: seed ${SEED} shard_${SHARD} gpu ${GPU} port ${PORT}"
log "container limits: ${QEVAL_AGENT_CONTAINER_LIMITS}"
start=$(date +%s)
set +e
nice -n 10 uv run qeval agent run \
  --harness "${HARNESS}" \
  --benchmark "${PREPARED}/tasks.jsonl" \
  --experiment "${EXPERIMENT}" \
  --set "engine.endpoint=http://127.0.0.1:${PORT}" \
  --set "generation.seed=${SEED}" \
  --subset-ids-file "${PREPARED}/subsets/shard_${SHARD}.json" >>"${LOG}" 2>&1
ec=$?
set -e
# exit 1 = some tasks failed or went unscored, a normal board outcome.
log "done exit=${ec} wall=$(( $(date +%s) - start ))s"
pkill -f "llama-server.*--port ${PORT}" 2>/dev/null || true
echo "NUDGE ARM SEED ${SEED} EXIT ${ec}"
