# MLX-LM engine infrastructure

This uses a pinned **uv** environment, not a container. `mlx-lm` runs the
Qwen3.6 weights natively on Apple Silicon unified memory via `mlx_lm.server`,
which exposes an OpenAI-compatible HTTP API (`/v1/chat/completions`,
`/v1/completions`, `/v1/models`).

**Apple Silicon only.** `mlx` and `mlx-lm` publish macOS arm64 wheels
exclusively — there is no CUDA or x86 path. This environment can only be
`uv sync`'d and run on the Mac Studio (or another M-series Mac).

## Dependencies

- `uv` (same tool as the core project).
- macOS on Apple Silicon (M-series). No GPU driver install is needed — MLX uses
  the Metal backend built into the OS.
- A registered Qwen3.6 **MLX** model directory under `QEVAL_MODEL_ROOT` (see
  `manifests/models.yaml` — models are never downloaded implicitly, spec 2.5).
  MLX needs an MLX-format checkpoint (e.g. `mlx-community/Qwen3.6-27B-4bit`),
  not a GGUF or safetensors HF checkpoint.

## Installation / version pinning

This directory is its own `uv` project (`pyproject.toml` + `uv.lock`),
**deliberately separate from the core `qeval` project** — the core
`pyproject.toml` never depends on mlx/mlx-lm (spec section 4.1).

```bash
cd infra/mlx_lm
uv sync --locked        # only succeeds on macOS arm64
```

To change the pinned MLX-LM version:

1. Edit the `mlx-lm==` pin in `infra/mlx_lm/pyproject.toml`.
2. Run `uv lock` inside `infra/mlx_lm/` and commit the regenerated `uv.lock`.
3. Update `env.lock.yaml`'s version fields and `engine_version_pin` in
   `configs/engines/mlx_lm_metal.yaml`.
4. Re-run the validation steps below on real hardware.

**Current status:** `env.lock.yaml` pins `mlx-lm==0.31.3` / `mlx==0.32.0`,
resolved via `uv lock` on 2026-07-18 (the lock file — every transitive
dependency, pinned and hashed — is real and committed; `mlx` carries a
`sys_platform == 'darwin'` marker). `validated_on_hardware` is `false`:
`uv sync` (which pulls the darwin arm64 wheels) has not been run, because this
was authored on a non-macOS development machine. Run it on the Mac Studio
before trusting it.

## Build / launch commands

```bash
export QEVAL_MODEL_ROOT=/path/to/models
./infra/mlx_lm/run_server.sh "$QEVAL_MODEL_ROOT/qwen3.6-27b-mlx-4bit"
```

`run_server.sh` runs `uv sync --locked` and then `uv run mlx_lm.server ...`
with explicit arguments — no implicit defaults, no model weights baked into
anything.

## Health checks

```bash
curl -sf http://127.0.0.1:8080/v1/models
uv run qeval engine health --config configs/engines/mlx_lm_metal.yaml
uv run qeval engine inspect --config configs/engines/mlx_lm_metal.yaml
```

## Validating a new pin

The MLX-LM bootstrap is successful only when, on the actual Mac Studio:

1. `uv sync --locked` inside `infra/mlx_lm/` completes without error.
2. `./infra/mlx_lm/run_server.sh` starts and the Qwen3.6-27B MLX checkpoint
   loads without falling back to swap (watch memory pressure — the whole point
   of unified memory is that a higher-bit model fits).
3. `curl -sf http://127.0.0.1:8080/v1/models` returns the served model id.
4. A deterministic smoke request against `/v1/chat/completions` succeeds.
5. `uv run qeval engine inspect --config configs/engines/mlx_lm_metal.yaml`
   captures the engine identity into provenance.

Only after all five pass should `env.lock.yaml`'s `validated_on_hardware` be
set to `true`, with `validated_at` filled in from what actually happened.

## Known limitations

- Managed launch (the harness starting/stopping the server itself) is not
  implemented; `qeval` only talks to an already-running server
  (`engine.launch_managed: false`). See `qeval.engines.mlx_lm.MLXLMAdapter`.
- The health and version-inspection endpoint choices in `MLXLMAdapter`
  (`/health`, `/v1/models`) follow mlx_lm.server's documented surface but have
  not been checked against a running server — re-verify on hardware.
- `mlx_lm.server` is single-process and serial: the adapter declares
  `concurrent_requests=false`, so an experiment requesting `concurrency>1`
  fails the capability gate rather than silently serializing.
- `uv run qeval doctor --profile mlx-lm-metal` checks for `uv`/the lock file's
  presence and Apple-Silicon macOS; it does not itself run `uv sync` or start
  the server.

## Provenance capture

`qeval run` records the resolved `engine.engine_version_pin` (from
`configs/engines/mlx_lm_metal.yaml`) and the live `/v1/models` response from
the running server (`engine.json`), plus host-side telemetry
(`hardware.json`, `telemetry.jsonl`). mlx_lm.server does not report its own
package version over HTTP, so the pinned `engine_version_pin` is the version of
record — cross-check it against `env.lock.yaml` manually until automated.
