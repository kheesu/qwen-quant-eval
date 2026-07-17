#!/usr/bin/env bash
# Thin wrapper around `qeval doctor` for people who haven't internalized `uv
# run` yet. Forwards all arguments, e.g. ./scripts/doctor.sh --profile core
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
uv run qeval doctor "$@"
