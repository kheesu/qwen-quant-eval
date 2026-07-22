#!/usr/bin/env bash
# Autonomous experiment campaign: run one or more sweeps unattended and come
# back to a complete, normalized result table.
#
# Each sweep condition manages its own engine (managed llama.cpp launches the
# right model per condition — see qeval.engines.render_launch_command), so a
# whole weight/kv/mtp ladder runs hands-off. Sweeps are RESUMABLE: re-running
# this script skips already-completed conditions. It continues past a failing
# condition (nothing aborts the campaign) and logs everything to a timestamped
# campaign directory.
#
# Usage:
#   ./scripts/evaluations/run_campaign.sh                       # the core set
#   ./scripts/evaluations/run_campaign.sh configs/sweeps/weight_quant_core.yaml ...
#
# Walk away with:
#   nohup ./scripts/evaluations/run_campaign.sh > /dev/null 2>&1 &
#   tail -f runs/campaigns/latest/campaign.log
#
# Preconditions (fail-closed if unmet — see README §7): engine built, weights
# downloaded + `qeval model verify`d, benchmark datasets prepared.
set -uo pipefail   # NOT -e: one failing sweep must not kill the campaign

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

# Default campaign = the runnable core sweeps (see README §7.7 mapping table).
DEFAULT_SWEEPS=(
  configs/sweeps/weight_quant_core.yaml
  configs/sweeps/kv_cache_core.yaml
  configs/sweeps/mtp_core.yaml
  configs/sweeps/generation_length_core.yaml
)
SWEEPS=("$@")
[ ${#SWEEPS[@]} -eq 0 ] && SWEEPS=("${DEFAULT_SWEEPS[@]}")

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
CAMPAIGN_DIR="runs/campaigns/${STAMP}"
mkdir -p "${CAMPAIGN_DIR}"
ln -sfn "${STAMP}" "runs/campaigns/latest"
LOG="${CAMPAIGN_DIR}/campaign.log"
SUMMARY="${CAMPAIGN_DIR}/summary.txt"

log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "${LOG}"; }

log "campaign ${STAMP} starting; sweeps: ${SWEEPS[*]}"

# --- preflight (advisory; each sweep still fails closed on its own) --------- #
uv run qeval doctor --profile core >>"${LOG}" 2>&1 || log "WARN: doctor reported issues (continuing)"

# --- run each sweep (resumable, continue-on-error) -------------------------- #
declare -a RESULTS
for sweep in "${SWEEPS[@]}"; do
  log "=== sweep: ${sweep} ==="
  if [ ! -f "${sweep}" ]; then
    log "  SKIP: ${sweep} not found"
    RESULTS+=("SKIP  ${sweep} (missing)")
    continue
  fi
  if uv run qeval sweep run --config "${sweep}" >>"${LOG}" 2>&1; then
    log "  OK: ${sweep}"
    RESULTS+=("OK    ${sweep}")
  else
    log "  FAILED (exit $?): ${sweep} — see ${LOG}; continuing"
    RESULTS+=("FAIL  ${sweep}")
  fi
done

# --- aggregate into the complete result table ------------------------------- #
log "=== exporting normalized long-format table ==="
LONG="${CAMPAIGN_DIR}/long.jsonl"
if uv run qeval export long-format --runs 'runs/*' --output "${LONG}" >>"${LOG}" 2>&1; then
  ROWS=$(wc -l <"${LONG}" 2>/dev/null || echo 0)
  log "  wrote ${ROWS} rows -> ${LONG}"
else
  log "  WARN: export failed — see ${LOG}"
fi

# --- write a human summary -------------------------------------------------- #
{
  echo "Campaign ${STAMP}"
  echo "Sweeps:"
  printf '  %s\n' "${RESULTS[@]}"
  echo
  echo "Result table: ${LONG}"
  echo "Run dirs:     runs/  (one immutable dir per condition)"
  echo
  echo "Next (fast, interactive) — analyze BF16/reference-relative deltas, e.g.:"
  echo "  uv run qeval analyze compare --input ${LONG} \\"
  echo "    --metric multiple_choice_correct --dimension weight_quant --reference q8_0 \\"
  echo "    --output ${CAMPAIGN_DIR}/weight_quant.compare.json"
  echo "  (pick --metric/--dimension/--reference per sweep; see README §7.8)"
} | tee "${SUMMARY}" | tee -a "${LOG}"

log "campaign ${STAMP} complete: ${CAMPAIGN_DIR}"
