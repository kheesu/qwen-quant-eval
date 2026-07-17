#!/usr/bin/env bash
# Run the deterministic smoke experiment (spec section 23). Forwards extra
# arguments to `qeval run`, e.g. ./scripts/run_smoke.sh --set generation.seed=7
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
uv run qeval run --config configs/experiments/smoke.yaml "$@"
