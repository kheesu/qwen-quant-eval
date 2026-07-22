#!/usr/bin/env bash
# Launch the vLLM OpenAI-compatible server from the pinned uv environment in
# this directory (spec sections 4.3, 11.2 — using `uv` instead of a
# container). Explicit serving arguments only, no implicit defaults; model
# weights are never baked into anything, they're read from QEVAL_MODEL_ROOT.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# Defaults to the repo's gitignored models/ dir (matches qeval's model_root()).
QEVAL_MODEL_ROOT="${QEVAL_MODEL_ROOT:-${REPO_ROOT}/models}"
MODEL_DIR="${1:-${QEVAL_MODEL_ROOT}/REPLACE_WITH_QWEN36_MODEL_DIR}"
PORT="${QEVAL_VLLM_PORT:-8000}"

cd "${SCRIPT_DIR}"
echo "== syncing pinned vLLM environment (uv sync --locked)"
uv sync --locked

echo "== starting vLLM server on 0.0.0.0:${PORT} serving ${MODEL_DIR}"
exec uv run vllm serve "${MODEL_DIR}" \
  --served-model-name qwen3.6-27b \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.90
