# Qwen3.6 Quantization Evaluation Harness

Reproducible infrastructure for evaluating Qwen3.6-27B across weight
quantizations, KV-cache precisions, MTP configurations, context/generation
lengths, inference engines (llama.cpp, vLLM), and hardware platforms (DGX
Spark, Mac Studio) — with complete provenance and append-only raw results.

## 1. What this repository does

- Resolves an experiment config into a fully-expanded, hashable
  `ResolvedExperimentConfig` — nothing about a run is implicit.
- Registers models by hash before use; refuses to run against an
  unregistered or hash-mismatched file.
- Talks to inference engines through one common `EngineAdapter` interface
  (OpenAI-compatible HTTP for the initial path) — benchmarks never contain
  engine-specific code.
- Runs a benchmark, scores responses with pluggable evaluators, and captures
  every request, response, metric, telemetry sample, and piece of provenance
  (git state, hardware, software versions, launch commands) into an
  immutable, timestamped run directory.
- Ships one working end-to-end example: a 10-example infrastructure smoke
  test that runs against an in-process mock engine with no GPU required.

## 2. Evaluation suite

On top of the bootstrap harness above, this repository also implements:

- **Suite planning**: `qeval suite plan` expands a benchmark suite into an
  immutable plan (example counts, token estimates, required capabilities)
  *before* any inference happens. `qeval suite run`/`resume` execute it,
  benchmark by benchmark, reusing the same run machinery as `qeval run`.
- **Nine repository-owned benchmark families**, each with a real dataset,
  adapter, and passing test — no external downloads required: multiple
  choice, math, code (sandboxed execution), structured output, long-context
  passkey retrieval, long-generation with checkpoint scoring, and a
  Chinese/Korean instruction-constraint subset. Run any of them via
  `qeval benchmark smoke`/`verify` or a full `qeval run`.
- **External benchmark wrappers** (MMLU-Pro, GPQA Diamond, AIME 2025,
  HumanEval+/MBPP+, LiveCodeBench, IFEval, BFCL, RULER, LongBench v2,
  JSONSchemaBench, ProcessBench): real, current commits pinned in
  `manifests/benchmark_sources.yaml`, config definitions in
  `configs/benchmarks/`, and a generic clone/verify contract
  (`qeval benchmark prepare`) — but none have been cloned, converted, or run
  yet. `qeval suite plan`/`benchmark verify` fail closed with a clear message
  until that happens.
- **Agent harnesses**: a fully working, deterministic reference tool-loop
  (`qeval agent run --harness configs/harnesses/reference_tool_loop.yaml`) —
  calculator, memory, file I/O, corpus search, mock API, budget-enforced,
  full trajectory capture. mini-SWE-agent/OpenCode/Hermes/Claude-Code-compat
  adapters exist and conform to the same interface but honestly raise
  "not installed" until prepared (see `manifests/harness_sources.yaml`).
- **LLM-as-a-judge**: pointwise judging (from the bootstrap), plus pairwise
  judging with A/B reversal consistency checking, an agent-trajectory rubric,
  deterministic trace segmentation, and judge calibration against labeled
  data (`qeval judge calibrate`).
- **Performance**: a reproducible workload generator, latency (p50/p95/p99)
  and concurrency-sweep runners against any engine, KV-cache/MTP condition
  helpers, and named sweep configs in `configs/sweeps/`
  (`qeval sweep plan`; `qeval sweep run` is intentionally not implemented —
  see its `--help` for why).
- **Exports**: `qeval export long-format`/`paired`/`trajectories` turn run
  directories into normalized per-example/paired/trajectory tables, keyed by
  a deterministic `condition_id`/`pairing_id` (`qeval.suites.matrix`).
- **Run archival**: `qeval run archive` verifies integrity, hashes the run,
  and gzips large plain-text logs without touching the canonical
  requests/responses/metrics records.

None of this has been run against a real model, and several pieces are
explicitly scaffolding rather than finished evaluations — see each module's
docstring and `manifests/*.yaml` for exact status. Running
`./scripts/validation/smoke_all_benchmarks.sh` exercises every repository-owned
benchmark and the reference harness end to end against the mock engine.

## 3. What this repository does not yet do

- No real Qwen3.6 weights are registered — `configs/models/example_model.yaml`
  is a 32-byte placeholder fixture, not a model.
- Neither `infra/llama_cpp/build_cuda.sh`/`build_metal.sh` nor the `infra/vllm`
  environment have been run on real target hardware (DGX Spark / Mac Studio).
  Both pin real, current versions — see `infra/llama_cpp/README.md` and
  `infra/vllm/README.md` for exactly what's been validated and what hasn't.
- No real benchmarks (MMLU, GSM8K, reasoning-trace corpora), no
  reasoning-trace judge pipeline beyond the schema/interface, no throughput/
  concurrency sweeps, no dashboards, no distributed execution, no automated
  quantization or model downloads. These are deliberately deferred — the
  goal of this repository is a stable foundation, not full coverage.

## 4. Installation

```bash
git clone <this-repo>
cd qwen36-quant-eval
uv sync --locked --all-groups
uv run qeval doctor --profile core
```

Or run `./scripts/bootstrap.sh`, which does the above plus a few sanity checks
and prints platform-specific next steps.

## 5. Starting an engine

The harness talks to engines over an OpenAI-compatible HTTP API. For the
smoke test, nothing needs to be started — the mock engine runs in-process.

For real engines:

```bash
# llama.cpp (build once, per backend)
./infra/llama_cpp/build_cuda.sh    # DGX Spark
./infra/llama_cpp/build_metal.sh   # Mac Studio
.vendor/llama.cpp/build-cuda/bin/llama-server --model "$QEVAL_MODEL_ROOT/..." --port 8080

# vLLM (pinned uv environment, not a container — see infra/vllm/README.md)
export QEVAL_MODEL_ROOT=/path/to/models
./infra/vllm/run_server.sh "$QEVAL_MODEL_ROOT/qwen3.6-27b"
```

Then point an experiment config's `engine:` section at the right
`configs/engines/*.yaml` and check it:

```bash
uv run qeval engine health --config configs/engines/llama_cpp_cuda.yaml
```

## 6. Running the smoke test

```bash
uv run qeval run --config configs/experiments/smoke.yaml
```

This is the harness's own self-test: it verifies the (placeholder) model,
health-checks the engine, captures provenance, submits 10 deterministic
requests, evaluates them, and writes a summary — finishing in the
`COMPLETED` state. Run it twice; you'll get two run directories with the
same config hash and identical rendered prompts.

## 7. Where results are stored

Every run gets its own directory under `runs/<UTC-timestamp>__<experiment-name>__<config-hash-prefix>/`,
containing (among other things) `resolved_config.yaml`, `config_hash.txt`,
`requests.jsonl`, `responses.jsonl`, `metrics.jsonl`, `telemetry.jsonl`,
`git.json`/`hardware.json`/`environment.json`, and `summary.json`. Raw records
are append-only and never overwritten — retrying an experiment always creates
a new run directory. Validate one with:

```bash
uv run qeval run validate --run-dir runs/<run-id>
```

## 8. Registering a model

1. Put the file(s) somewhere under `$QEVAL_MODEL_ROOT` (never committed to git).
2. Hash it: `./scripts/hash_file.sh /path/to/file`.
3. Write a `configs/models/<name>.yaml` manifest (copy
   `configs/models/example_model.yaml` as a template — `id`, `source`,
   `format`, `quantization`, `files[].sha256`/`size_bytes`, `compatible_engines`).
4. Add an entry to `manifests/models.yaml` pointing at it.
5. `uv run qeval model verify --config configs/models/<name>.yaml`.

Model weights are never downloaded implicitly by this harness.

## 9. Adding a benchmark

Implement the `Benchmark` protocol (`src/qeval/benchmarks/base.py`) —
`load_examples`, `build_request`, `evaluate` — and register it in
`src/qeval/benchmarks/registry.py`. See `exact_match.py` for the template.
Benchmarks never call an inference engine directly. Datasets are JSON Lines
(`id`, `messages`, `expected`, `metadata`) under `datasets/`.

## 10. Reproducing a completed run

A completed run can be reproduced from: the repository commit recorded in
`git.json`, the exact `resolved_config.yaml` (or its `config_hash.txt`), the
model manifest it verified against (`model.json`), the engine it ran against
(`engine.json`), and the dataset it used (`dataset.json`). Re-run with:

```bash
uv run qeval run --config <path-to-the-original-experiment-config>
```

Non-deterministic or remote systems (real model inference, judge APIs) won't
produce byte-identical output, but every setting needed to characterize the
difference is captured.

## Repository layout

See `AGENTS.md` for the rules that keep this maintainable, and
`AGENT_BOOTSTRAP.md` for a first-five-minutes checklist. Component-level docs
live in `infra/llama_cpp/README.md`, `infra/vllm/README.md`, and
`datasets/README.md`.
