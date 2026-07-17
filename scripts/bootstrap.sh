#!/usr/bin/env bash
# Root bootstrap (spec section 22.1). Installs dependencies, creates local
# data directories, runs the core doctor profile, and runs unit tests. Does
# NOT install system packages automatically — it tells you what's missing and
# stops.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SCRIPT_DIR}/.."
cd "${REPO_ROOT}"

OS="$(uname -s)"
ARCH="$(uname -m)"
echo "== detected platform: ${OS}/${ARCH}"

missing=()
for tool in git uv; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    missing+=("${tool}")
  fi
done
if [ "${#missing[@]}" -gt 0 ]; then
  echo "missing required tools: ${missing[*]}" >&2
  echo "install them yourself and re-run this script — bootstrap.sh will not" >&2
  echo "install system packages automatically (spec section 22.1)." >&2
  exit 1
fi

echo "== syncing project dependencies (uv sync --locked --all-groups)"
uv sync --locked --all-groups

echo "== creating local data directories"
mkdir -p runs reports .cache/model_verification .vendor

echo "== running core doctor profile"
uv run qeval doctor --profile core

echo "== running unit tests"
uv run pytest tests/unit

echo
echo "== bootstrap complete. Next steps for ${OS}/${ARCH}:"
case "${OS}" in
  Linux)
    echo "  - DGX Spark / any CUDA Linux box:"
    echo "      ./infra/llama_cpp/build_cuda.sh"
    echo "      docker compose -f infra/vllm/compose.yaml up   (see infra/vllm/README.md)"
    echo "      uv run qeval doctor --profile llama-cpp-cuda"
    echo "      uv run qeval doctor --profile vllm-dgx"
    ;;
  Darwin)
    echo "  - Mac Studio:"
    echo "      ./infra/llama_cpp/build_metal.sh"
    echo "      uv run qeval doctor --profile llama-cpp-metal"
    ;;
  *)
    echo "  - Unrecognized OS '${OS}'; only the core profile and the mock engine are supported."
    ;;
esac
echo "  - Everyone: ./scripts/run_smoke.sh"
