#!/usr/bin/env bash
# Launch the MLX-LM OpenAI-compatible server from the pinned uv environment in
# this directory (Apple Silicon / Mac Studio only). Explicit serving arguments
# only, no implicit defaults; model weights are never baked into anything, they
# are read from QEVAL_MODEL_ROOT.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# Defaults to the repo's gitignored models/ dir (matches qeval's model_root()).
QEVAL_MODEL_ROOT="${QEVAL_MODEL_ROOT:-${REPO_ROOT}/models}"
MODEL_DIR="${1:-${QEVAL_MODEL_ROOT}/REPLACE_WITH_QWEN36_MLX_MODEL_DIR}"
PORT="${QEVAL_MLX_PORT:-8080}"

cd "${SCRIPT_DIR}"
echo "== syncing pinned MLX-LM environment (uv sync --locked)"
uv sync --locked

echo "== starting mlx_lm.server on 127.0.0.1:${PORT} serving ${MODEL_DIR}"
exec uv run mlx_lm.server \
  --model "${MODEL_DIR}" \
  --host 127.0.0.1 \
  --port "${PORT}"
