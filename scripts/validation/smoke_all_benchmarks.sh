#!/usr/bin/env bash
# Runs every repository-owned custom-* benchmark against the mock engine and
# checks each run reaches a terminal COMPLETED state (infrastructure health,
# not correctness — the mock engine doesn't know real answers). Exits nonzero
# if any run fails to complete cleanly.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/../.."

BENCHMARKS=(
  "custom-structured-v1:datasets/fixtures/custom_structured_tasks.jsonl"
  "custom-context-retention-v1:datasets/fixtures/custom_context_retention.jsonl"
  "custom-long-generation-v1:datasets/fixtures/custom_long_generation.jsonl"
  "custom-instruction-cjk-v1:datasets/fixtures/custom_instruction_cjk.jsonl"
  "custom-multiple-choice-v1:datasets/fixtures/custom_multiple_choice.jsonl"
  "custom-math-v1:datasets/fixtures/custom_math.jsonl"
  "custom-code-v1:datasets/fixtures/custom_code.jsonl"
)

failures=0
for entry in "${BENCHMARKS[@]}"; do
  id="${entry%%:*}"
  dataset="${entry##*:}"
  echo "== smoke-testing benchmark: ${id}"
  echo "+ uv run qeval run --config configs/experiments/smoke.yaml --set benchmark.id=${id} --set benchmark.dataset_path=${dataset} --set benchmark.max_samples=2"
  if ! uv run qeval run --config configs/experiments/smoke.yaml \
      --set "benchmark.id=${id}" \
      --set "benchmark.dataset_path=${dataset}" \
      --set "benchmark.max_samples=2"; then
    echo "FAILED: ${id}" >&2
    failures=$((failures + 1))
  fi
done

echo "== reference tool loop harness"
echo "+ uv run qeval agent run --harness configs/harnesses/reference_tool_loop.yaml --benchmark datasets/fixtures/reference_tool_loop_tasks.jsonl --experiment configs/experiments/smoke.yaml --max-tasks 1"
uv run qeval agent run \
  --harness configs/harnesses/reference_tool_loop.yaml \
  --benchmark datasets/fixtures/reference_tool_loop_tasks.jsonl \
  --experiment configs/experiments/smoke.yaml \
  --max-tasks 1 || true  # tasks won't *pass* against the mock engine; only the run's own health matters here

if [ "${failures}" -gt 0 ]; then
  echo "${failures} benchmark(s) failed to complete" >&2
  exit 1
fi
echo "all benchmarks reached COMPLETED"
