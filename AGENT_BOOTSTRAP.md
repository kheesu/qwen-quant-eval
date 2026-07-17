# Agent bootstrap

A practical first-five-minutes checklist for an agent (or a new contributor)
picking up work in this repository. See `AGENTS.md` for the rules; this file
is "what to run," not "what to follow."

## 1. Orient

```bash
cat README.md              # what this repo does / doesn't do yet
uv run qeval --help
uv run qeval doctor --profile core
```

## 2. Sync and verify the baseline works

```bash
uv sync --locked --all-groups
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest
```

All of the above must pass on a clean checkout with no GPU, no model weights,
and no network access beyond PyPI during `uv sync`. If any of them fail on
`main`, that's a bug in the repo, not something to route around.

## 3. Run the smoke experiment

```bash
uv run qeval run --config configs/experiments/smoke.yaml
run_dir=$(ls -dt runs/*/ | head -1)
uv run qeval run validate --run-dir "$run_dir"
uv run qeval summarize --run-dir "$run_dir"
```

This uses the in-process mock engine — no GPU, no real model. If this doesn't
end in `COMPLETED` with 10/10 samples completed, something is broken at the
core-infrastructure level; fix that before touching anything engine-specific.

## 4. Figure out what you were actually asked to do

- **Adding a benchmark?** Start at `src/qeval/benchmarks/exact_match.py` and
  `configs/benchmarks/smoke_exact_match.yaml` as the template. Register it in
  `src/qeval/benchmarks/registry.py`. It must not import anything
  engine-specific.
- **Adding an evaluator?** Start at `src/qeval/evaluators/exact_match.py`.
  Register it in `src/qeval/evaluators/__init__.py`. Decide explicitly what it
  returns when it can't compute a value (`value=None` + a `metadata["reason"]`
  — never a silent 0).
- **Wiring up a real engine?** The interface is `qeval.engines.base.EngineAdapter`.
  `mock.py` is the simplest real implementation to read first; `llama_cpp.py`
  and `vllm.py` are the ones that talk to actual servers. Both share
  `openai_http.py` — engine-specific code should be limited to `capabilities()`,
  `inspect()`, and how the process/container is started.
- **Registering a real Qwen3.6 model?** Follow `configs/models/example_model.yaml`
  as a template, add an entry to `manifests/models.yaml`, then
  `uv run qeval model verify --config configs/models/<your-file>.yaml`. Never
  hand-write a hash — use `./scripts/hash_file.sh <path>`.
- **Building/validating an engine on real hardware?** See
  `infra/llama_cpp/README.md` or `infra/vllm/README.md`. These are the only
  places allowed to do anything expensive (multi-GB downloads, GPU builds) —
  don't trigger them without the user asking for it on the actual target
  machine.

## 5. Before calling anything done

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest
```

If you touched `src/qeval/schemas.py`, re-run `uv run qeval config resolve
--config configs/experiments/smoke.yaml` — a schema change that breaks the
example configs is a change that isn't done yet.
