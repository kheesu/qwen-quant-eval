# Qwen3.6 Quantization Evaluation Harness

Reproducible infrastructure for evaluating Qwen3.6-27B across weight
quantizations, KV-cache precisions, MTP configurations, context/generation
lengths, inference engines (llama.cpp, vLLM, MLX-LM), and hardware platforms
(DGX Spark, Mac Studio) — with complete provenance and append-only raw results.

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
- **External benchmarks**: a converter layer (`qeval.external.converters`)
  turns upstream Hugging Face datasets into canonical
  `datasets/prepared/<id>/examples.jsonl` via `qeval benchmark prepare`
  (explicit, network-gated). Converters ship for **MMLU-Pro,
  GPQA Diamond (gated), AIME 2025, HumanEval+/MBPP+, IFEval, ProcessBench,
  LongBench v2, JSONSchemaBench, LiveCodeBench, and BFCL v4** — each wired to a
  real evaluator, with frozen screening subsets. The prepared data is
  gitignored (derived/licensed); a committed `prepare_manifest.json` records
  provenance. **RULER** is repository-owned instead: a deterministic offline
  generator (`qeval.benchmarks.ruler_synthetic`, run via
  `scripts/generate_ruler.py`) produces the needle/multi-key/distractor/
  variable-tracking shapes with no network or external mirror.
- **Fidelity (RQ1)**: teacher-forced logprob scoring and perplexity against
  vLLM/llama.cpp (`qeval fidelity perplexity`, `qeval divergence teacher-forced
  trace|compare`) — top-k-truncated KL, top-1 agreement, and top-k overlap
  vs a reference trace. Implemented and mock-tested; every artifact records
  `validated_on_hardware: false`.
- **Agent harnesses**: a fully working, deterministic reference tool-loop
  (`qeval agent run --harness configs/harnesses/reference_tool_loop.yaml`).
  mini-SWE-agent is a real adapter (`qeval agent prepare` vendors it; pinned
  `infra/mini_swe_agent`), fail-closed until prepared and not yet
  hardware-validated. OpenCode/Hermes/Claude-Code-compat remain honest stubs
  (Hermes now resolved to NousResearch/hermes-agent).
- **LLM-as-a-judge**: pointwise judging (from the bootstrap), plus pairwise
  judging with A/B reversal consistency checking, an agent-trajectory rubric,
  deterministic trace segmentation, and judge calibration against labeled
  data (`qeval judge calibrate`; ProcessBench is preparable as calibration
  data).
- **Performance**: a reproducible workload generator, latency (p50/p95/p99)
  and concurrency-sweep runners against any engine, KV-cache/MTP condition
  helpers, and named sweep configs in `configs/sweeps/`.
- **Sweeps**: `qeval sweep plan` expands a sweep; `qeval sweep run` executes a
  schema-version-2 sweep whose `dimension_bindings` translate each dimension to
  explicit experiment overrides — one immutable run dir per condition, with
  `sweep resume` and `--dry-run`.
- **Analysis**: `qeval analyze compare`/`variance` compute paired deltas,
  bootstrap CIs, McNemar tests, effect sizes, and Holm–Bonferroni correction
  over the exported long-format tables (pure stdlib).
- **Exports**: `qeval export long-format`/`paired`/`trajectories` turn run
  directories into normalized per-example/paired/trajectory tables, keyed by
  a deterministic `condition_id`/`pairing_id` (`qeval.suites.matrix`).
- **Run archival**: `qeval run archive` verifies integrity, hashes the run,
  and gzips large plain-text logs without touching the canonical
  requests/responses/metrics records.

No inference has been run against a real Qwen3.6 model, and several pieces are
scaffolding rather than finished evaluations — see each module's docstring and
`manifests/*.yaml` for exact status. Running
`./scripts/validation/smoke_all_benchmarks.sh` exercises every repository-owned
benchmark and the reference harness end to end against the mock engine.

## 3. What this repository does not yet do

- No real Qwen3.6 weights are downloaded. 22 candidate quantizations are frozen
  as manifests (`configs/models/qwen36-*.yaml`, pinned commit + expected
  sha256) but `qeval model verify` fails closed until they are deliberately
  fetched.
- No engine has run on real target hardware. `infra/llama_cpp`, `infra/vllm`,
  `infra/mlx_lm`, and `infra/mini_swe_agent` all pin real, current versions but
  carry `validated_on_hardware: false` — see each `README.md`.
- The fidelity, sweep-run, and mini-SWE-agent paths are implemented and
  mock-tested but not validated against a real engine/model/tool.
- Benchmark caveats: IFEval converts only the ~52% of rows whose instruction
  types are implemented; LiveCodeBench and BFCL convert their stdin/stdout and
  single-turn-AST subsets respectively (functional / multi-turn / executable
  items are skipped and counted); RULER's synthetic context length is a
  word-count estimate pending exact-tokenizer alignment. No dashboards, no
  distributed execution, no automated quantization. These are deliberately
  deferred — the goal is a stable, honest foundation, not full coverage.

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

## 7. Running the experiments end-to-end (real hardware)

This is the complete, ordered pipeline for producing real results on a target
machine (DGX Spark or Mac Studio). **Every step is deliberate: this harness
never auto-downloads weights, never starts an engine for you, and never fetches
gated data silently** (spec 5, 2.5). Each step fails closed, so you cannot skip
a gate by accident. There is intentionally no single "do everything" script —
run the steps below in order.

Throughout, `$QEVAL_MODEL_ROOT` is the directory that holds model files (never
committed). **It is optional: if unset it defaults to a gitignored `models/`
directory in the repo** (created by `qeval doctor`), so you can just drop
weights there. `HF_TOKEN` must be exported for any gated download.

### 7.1 One-time setup

```bash
uv sync --locked --all-groups          # core + prepare + dev groups
uv sync --group prepare                # ensure datasets/huggingface_hub present
export HF_TOKEN=hf_...                  # only needed for gated repos/datasets
# Optional — defaults to ./models (gitignored) if unset:
# export QEVAL_MODEL_ROOT=/path/to/models
uv run qeval doctor --profile core     # creates the model root; must report "ready"
```

### 7.2 Fetch the weights (manual, by design)

Weights are **never** downloaded by the harness. Download them yourself into
the model root, laying files out to match the `files[].path` in the model
manifest you intend to use (`configs/models/qwen36-*.yaml`; registry:
`manifests/models.yaml`). Example for one GGUF (`${QEVAL_MODEL_ROOT:-models}`
uses your override or the default `models/`):

```bash
huggingface-cli download bartowski/Qwen_Qwen3.6-27B-GGUF \
  Qwen_Qwen3.6-27B-Q4_K_M.gguf \
  --local-dir "${QEVAL_MODEL_ROOT:-models}/qwen36-27b-gguf-q4-k-m"
```

Some repos (the BF16 checkpoint, and datasets like GPQA) are **gated** — accept
their terms on the Hub first and have `HF_TOKEN` set. To build the *controlled*
GGUF track (BF16 GGUF + the whole quant ladder from one source, project map
§4.1) instead of downloading community files, download only the BF16
safetensors and run `infra/llama_cpp/produce_controlled_gguf.sh` (see
`infra/llama_cpp/README.md`).

### 7.3 Verify the weights

```bash
uv run qeval model verify --config configs/models/qwen36-27b-gguf-q4-k-m.yaml
```

This hashes the on-disk file and refuses to proceed unless it matches the frozen
`sha256`. (Locally-built controlled-track files won't match the community oids —
record their own hashes into the manifest first; see the llama.cpp README.)

### 7.4 Build and launch the engine

```bash
# llama.cpp — build once per backend, then launch a server
./infra/llama_cpp/build_cuda.sh        # DGX Spark    (or build_metal.sh on Mac)
.vendor/llama.cpp/build-cuda/bin/llama-server \
  --model "${QEVAL_MODEL_ROOT:-models}/qwen36-27b-gguf-q4-k-m/Qwen_Qwen3.6-27B-Q4_K_M.gguf" \
  --host 127.0.0.1 --port 8080

# vLLM — pinned uv env (see infra/vllm/README.md; defaults the model root to ./models)
./infra/vllm/run_server.sh "${QEVAL_MODEL_ROOT:-models}/qwen36-27b-bf16"

# Confirm the harness can reach it (and, for KV/MTP runs, that the engine
# CONFIRMS the requested settings — validation fails closed otherwise):
uv run qeval engine health --config configs/engines/llama_cpp_cuda.yaml
```

### 7.5 Prepare the benchmark datasets

Each external benchmark is fetched+converted explicitly (network-gated).
RULER is generated locally. Do this once per benchmark you plan to run:

```bash
# external converters (repeat per benchmark; GPQA needs HF_TOKEN)
uv run qeval benchmark prepare --config configs/benchmarks/mmlu_pro.yaml
uv run qeval benchmark prepare --config configs/benchmarks/gpqa_diamond.yaml
uv run qeval benchmark prepare --config configs/benchmarks/aime_2025.yaml
uv run qeval benchmark prepare --config configs/benchmarks/humaneval_plus.yaml
uv run qeval benchmark prepare --config configs/benchmarks/mbpp_plus.yaml
uv run qeval benchmark prepare --config configs/benchmarks/ifeval.yaml
uv run qeval benchmark prepare --config configs/benchmarks/longbench_v2.yaml
uv run qeval benchmark prepare --config configs/benchmarks/jsonschema_bench.yaml
uv run qeval benchmark prepare --config configs/benchmarks/livecodebench.yaml
uv run qeval benchmark prepare --config configs/benchmarks/bfcl_v4.yaml
uv run qeval benchmark prepare --config configs/benchmarks/processbench.yaml   # judge calibration data

# RULER: repository-owned, generated offline (no network)
uv run python scripts/generate_ruler.py

# Optionally freeze a fixed screening subset (spec 8.5), e.g. date-stratified LCB:
uv run python scripts/freeze_subset.py --benchmark livecodebench \
  --name screen_200 --size 200 --stratify-by contest_date --seed 42
```

### 7.6 Establish BF16 parity FIRST (required gate)

Per the project map §3.2/§3.4, **no engine-level quality result may be
interpreted until BF16 parity is measured.** Run the same benchmark against
llama.cpp BF16 and vLLM BF16 and compare outputs before trusting any quant
result. See `configs/sweeps/engine_parity.yaml` (run as two standalone
experiment configs — its header explains why) and
`qeval divergence teacher-forced compare` for logit-level agreement.

### 7.7 Run the experiments

```bash
# (a) A single condition
uv run qeval run --config configs/experiments/qwen36_q4_llama_cpp.yaml

# (b) A full capability suite (plan first — no inference — then run)
uv run qeval suite plan \
  --suite configs/benchmark_suites/model_core.yaml \
  --experiment configs/experiments/qwen36_q4_llama_cpp.yaml
uv run qeval suite run \
  --suite configs/benchmark_suites/model_core.yaml \
  --experiment configs/experiments/qwen36_q4_llama_cpp.yaml \
  --suite-manifest runs/model-core.manifest.json
# resume an interrupted suite:
uv run qeval suite resume --suite-manifest runs/model-core.manifest.json

# (c) A sweep — always --dry-run first to inspect the expanded conditions
uv run qeval sweep run --config configs/sweeps/weight_quant_core.yaml --dry-run
uv run qeval sweep run --config configs/sweeps/weight_quant_core.yaml
# add --max-conditions N to smoke a few cells; --stop-on-failure to fail fast;
# --skip-unmatched-hardware for host-gated sweeps; sweep re-runs are resumable.
```

Which sweep produces which part of the report:

| Sweep config | Report section |
|---|---|
| `weight_quant_core.yaml` | §3 quality frontier (Section A) |
| `context_length_core.yaml` | §5 context-length degradation (Section B) |
| `generation_length_core.yaml` | §5 generation-length errors (Section C) |
| `kv_cache_core.yaml` | §6 KV-cache precision (Section D) |
| `mtp_core.yaml` | §7 MTP depth (Section E) |
| `engine_parity.yaml`, `hardware_parity.yaml` | §9/§10 — run as paired standalone configs (see their headers), not `sweep run` |
| `harness_quant_core.yaml` | agent tool-use — run via `qeval agent run`, not `sweep run` |

### 7.8 Export and analyze

```bash
# normalized per-example table across all runs
uv run qeval export long-format --runs 'runs/*' --output analysis/long.jsonl

# BF16-relative paired deltas with bootstrap CIs, McNemar, Holm–Bonferroni
uv run qeval analyze compare --input analysis/long.jsonl \
  --metric multiple_choice_correct --dimension weight_quant --reference bf16 \
  --output analysis/weight_quant.compare.json
uv run qeval analyze variance --input analysis/long.jsonl \
  --metric multiple_choice_correct --output analysis/variance.json

# paired export for a specific reference vs. a varying dimension
uv run qeval export paired --runs 'runs/*' \
  --reference-condition-value bf16 --comparison-dimension weight_quant \
  --output analysis/paired.jsonl
```

### 7.9 Reasoning judges (optional — needs API keys)

```bash
uv run qeval export trajectories --runs 'runs/*' --output analysis/traces.jsonl
uv run qeval judge run --judge configs/judges/<judge>.yaml \
  --input <JudgeRequest.jsonl> --output analysis/judgments.jsonl
uv run qeval judge calibrate --labels datasets/human_calibration/labels.jsonl
```

Judges must be calibrated against human labels before their numbers are
reportable — follow `docs/human_calibration_protocol.md` (stratified sampling,
blinding, double-annotation) to produce the label set.

### 7.10 Provenance and archival

Every run writes an immutable directory (see §8). Validate and archive:

```bash
uv run qeval run validate --run-dir runs/<run-id>
uv run qeval run archive  --run-dir runs/<run-id>
```

### 7.11 Running autonomously (unattended campaign)

Once weights are downloaded+verified, the engine is built, and datasets are
prepared (7.2–7.5), a whole campaign runs hands-off. The key enabler: with a
**managed** llama.cpp engine (`launch_managed: true`, the default in
`configs/engines/llama_cpp_*.yaml`), the harness starts `llama-server` for each
condition, health-checks it, runs the benchmarks, and tears it down — and the
`{model_path}`/`{ctx_size}`/`{n_parallel}` placeholders are filled from each
resolved condition, so a weight/KV/MTP ladder **launches each model in turn on
its own**. No per-model babysitting.

```bash
# One sweep, unattended (resumable — re-run to continue after an interruption):
uv run qeval sweep run --config configs/sweeps/weight_quant_core.yaml

# A full campaign of sweeps + a normalized result table, walk-away style:
nohup ./scripts/evaluations/run_campaign.sh > /dev/null 2>&1 &
tail -f runs/campaigns/latest/campaign.log
```

`run_campaign.sh` runs the core sweeps (or the ones you name), **continues past
any failing condition**, exports the combined `long.jsonl` result table, and
writes `runs/campaigns/<stamp>/summary.txt`. Come back to one immutable run dir
per condition plus the aggregated table; then run the fast `qeval analyze`
step (7.8). Notes:

- Only **llama.cpp** supports managed launch. vLLM/MLX must be started manually
  (7.4), so autonomous multi-model sweeps on those engines aren't supported yet
  — run one model per manual server there.
- Each condition is a fresh server process; a crash in one condition is logged
  and skipped, not fatal to the campaign.

## 8. Where results are stored

Every run gets its own directory under `runs/<UTC-timestamp>__<experiment-name>__<config-hash-prefix>/`,
containing (among other things) `resolved_config.yaml`, `config_hash.txt`,
`requests.jsonl`, `responses.jsonl`, `metrics.jsonl`, `telemetry.jsonl`,
`git.json`/`hardware.json`/`environment.json`, and `summary.json`. Raw records
are append-only and never overwritten — retrying an experiment always creates
a new run directory. Validate one with:

```bash
uv run qeval run validate --run-dir runs/<run-id>
```

## 9. Registering a model

1. Put the file(s) under the model root (`$QEVAL_MODEL_ROOT`, or the default
   gitignored `models/`) — never committed to git. `files[].path` in the
   manifest is resolved relative to that root.
2. Hash it: `./scripts/hash_file.sh /path/to/file`.
3. Write a `configs/models/<name>.yaml` manifest (copy
   `configs/models/example_model.yaml` as a template — `id`, `source`,
   `format`, `quantization`, `files[].sha256`/`size_bytes`, `compatible_engines`).
4. Add an entry to `manifests/models.yaml` pointing at it.
5. `uv run qeval model verify --config configs/models/<name>.yaml`.

Model weights are never downloaded implicitly by this harness. 22 Qwen3.6-27B
candidates are already registered as frozen manifests (`configs/models/qwen36-*.yaml`);
regenerate or add one from Hugging Face metadata with
`python scripts/hf_manifest_helper.py --repo <hf-id> --manifest-id <id> ...`
(no download — it records the expected LFS sha256).

## 10. Adding a benchmark

Implement the `Benchmark` protocol (`src/qeval/benchmarks/base.py`) —
`load_examples`, `build_request`, `evaluate` — and register it in
`src/qeval/benchmarks/registry.py`. See `exact_match.py` for the template.
Benchmarks never call an inference engine directly. Datasets are JSON Lines
(`id`, `messages`, `expected`, `metadata`) under `datasets/`.

## 11. Reproducing a completed run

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
