# Agent rules for this repository

These rules exist so results stay reproducible and traceable six months from
now. If a change would violate one of these, stop and ask rather than finding
a workaround.

## Non-negotiable

- **Preserve public interfaces.** `EngineAdapter`, `Benchmark`, `Evaluator`,
  `JudgeProvider`, and the run-directory contract (`qeval.run.RUN_DIR_FILES`)
  are load-bearing. Changing their shape breaks every existing config and run.
- **No hidden defaults.** Every field that affects an evaluation belongs in
  `qeval.schemas.ResolvedExperimentConfig`, with `extra="forbid"`. If you add a
  new knob, add it to the schema, not as an untracked kwarg somewhere.
- **No unpinned dependencies.** Core `pyproject.toml` never gains a dependency
  on vLLM, PyTorch, or CUDA. New engine/judge dependencies go in their own
  isolated environment (`infra/vllm/`) or dependency group (`judge`).
- **Do not modify raw run outputs.** `requests.jsonl`, `responses.jsonl`,
  `metrics.jsonl`, `telemetry.jsonl`, `events.jsonl` are append-only once
  written. `summary.json` may be regenerated; the rest may not.
- **Add tests for every new adapter or evaluator.** A new `EngineAdapter`
  needs at least a capability-declaration test and an `inspect()`/
  `healthcheck()` test against a mock server. A new `Evaluator` needs a
  missing-value-behavior test (what does it return when it can't compute?).
- **Keep engine-specific logic out of benchmarks.** `qeval/benchmarks/*.py`
  must not import `httpx`, `subprocess`, or anything from `qeval/engines/`.
  Benchmarks build requests and score responses; they never make them.
- **Update schemas and example configs together.** If you add a field to
  `qeval.schemas`, update the matching example under `configs/` in the same
  change, or `config resolve` on the examples will start failing.
- **Run formatting, typing, and tests before calling something done:**
  ```bash
  uv run ruff check .
  uv run ruff format --check .
  uv run mypy src
  uv run pytest
  ```
- **Never run expensive model evaluations without explicit authorization.**
  Don't download real Qwen3.6 weights, don't `uv sync` the `infra/vllm`
  environment, and don't run `infra/llama_cpp/build_cuda.sh`/`build_metal.sh`
  unless the user has explicitly asked for it on the actual target hardware.

## Where things live

- `src/qeval/schemas.py` — every config/record shape, all with
  `extra="forbid"`.
- `src/qeval/config.py` — YAML loading, `includes:` resolution, overrides,
  hashing. Read this before changing how experiments are authored.
- `src/qeval/run.py` — the run state machine and run-directory contract.
- `src/qeval/engines/` — one adapter per engine, all behind the same
  `EngineAdapter` interface. `capabilities.py` is what an experiment checks
  before submitting any requests.
- `src/qeval/benchmarks/`, `src/qeval/evaluators/` — decoupled on purpose; a
  benchmark names which evaluators to run, it doesn't implement scoring logic
  inline (except the trivial glue in `benchmarks/exact_match.py`).
- `infra/llama_cpp/`, `infra/vllm/` — engine-specific build/environment setup.
  Nothing here is imported by `src/qeval`; the harness only ever talks to a
  running server over HTTP.

## Honesty about validation status

Several placeholders in this repository are real but unvalidated: a real
llama.cpp commit pin that hasn't been built with `-DGGML_CUDA=ON`, a real
`uv.lock` for vLLM that hasn't been `uv sync`'d, a real PyPI wheel digest that
hasn't been run on a DGX Spark. Don't upgrade "resolved a real version" into
"confirmed working" in commit messages, docs, or conversation — check
`validated_on_hardware` / `validated_at` fields before claiming otherwise.
