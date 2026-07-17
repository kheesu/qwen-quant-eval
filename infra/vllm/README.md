# vLLM engine infrastructure

This uses a pinned **uv** environment, not a container. vLLM publishes
`manylinux_2_28` wheels for both `x86_64` and `aarch64` on PyPI, and its
`torch` dependency pulls CUDA 13 runtime packages automatically on Linux (see
`env.lock.yaml`), so there's no need for a container just to isolate CUDA/
PyTorch — a dedicated `uv` project does that isolation just as well and is
simpler to inspect and rebuild.

## Dependencies

- `uv` (same tool as the core project).
- An NVIDIA driver on the host supporting the CUDA version torch pulls in
  (see `env.lock.yaml`; currently CUDA 13.0.x). No system CUDA toolkit install
  is required — the pip/uv-installed `nvidia-*-cu13` packages provide the
  runtime libraries.
- A registered Qwen3.6 model directory under `QEVAL_MODEL_ROOT` (see
  `manifests/models.yaml` — models are never downloaded implicitly, spec 2.5).

## Installation / version pinning

This directory is its own `uv` project (`pyproject.toml` + `uv.lock`),
**deliberately separate from the core `qeval` project** — the core
`pyproject.toml` never depends on vllm/torch/CUDA (spec section 4.1).

```bash
cd infra/vllm
uv sync --locked
```

To change the pinned vLLM version:

1. Edit the `vllm==` pin in `infra/vllm/pyproject.toml`.
2. Run `uv lock` inside `infra/vllm/` (metadata-only — cheap, no large
   downloads) and commit the regenerated `uv.lock`.
3. Update `env.lock.yaml`'s version fields.
4. Re-run the validation steps below on real hardware.

**Current status:** `env.lock.yaml` pins `vllm==0.25.1` / `torch==2.11.0`,
resolved via `uv lock` on 2026-07-17 (the lock file itself — every transitive
dependency, pinned and hashed — is real and committed). `validated_on_hardware`
is `false`: `uv sync` (the actual multi-gigabyte install) has not been run,
because this was authored on a shared, non-Spark development machine. Run it
on the DGX Spark before trusting it.

## Build / launch commands

```bash
export QEVAL_MODEL_ROOT=/path/to/models
./infra/vllm/run_server.sh "$QEVAL_MODEL_ROOT/qwen3.6-27b"
```

`run_server.sh` runs `uv sync --locked` and then `uv run vllm serve ...` with
explicit arguments — no implicit defaults, no model weights or tokens baked
into anything.

## Health checks

```bash
curl -sf http://127.0.0.1:8000/health
uv run qeval engine health --config configs/engines/vllm_dgx.yaml
uv run qeval engine inspect --config configs/engines/vllm_dgx.yaml
```

## Validating a new pin (spec section 11.3)

The vLLM bootstrap is successful only when, on the actual target machine:

1. `uv sync --locked` inside `infra/vllm/` completes without error.
2. `uv run python -c "import torch; print(torch.cuda.get_device_name(0))"`
   shows the expected GPU (confirming the CUDA wheels actually work with the
   host driver and GB10's compute capability — this is the step most likely
   to fail first, since it wasn't checked on real hardware).
3. `./infra/vllm/run_server.sh` starts and Qwen3.6-27B loads without CPU or
   disk offloading (check server logs for offload warnings).
4. `curl -sf http://127.0.0.1:8000/health` succeeds.
5. A deterministic smoke request against `/v1/chat/completions` succeeds.
6. `uv run qeval engine inspect --config configs/engines/vllm_dgx.yaml`
   captures the engine version into provenance.

Only after all six pass should `env.lock.yaml`'s `validated_on_hardware` be
set to `true`, with `validated_at` and the observed CUDA/driver behavior
filled in from what actually happened — not from the wheel metadata.

## Known limitations

- Managed launch (the harness starting/stopping the server itself) is not
  implemented; `qeval` only talks to an already-running vLLM server
  (`engine.launch_managed: false`). See `qeval.engines.vllm.VLLMAdapter`.
- `uv run qeval doctor --profile vllm-dgx` checks for `uv`/the lock file's
  presence and `nvidia-smi`; it does not itself run `uv sync` or start the
  server.
- No automated check that the aarch64 CUDA13 wheels actually support GB10's
  specific Blackwell compute capability — that can only be confirmed by
  running step 2 of the validation list above on real hardware.

## Provenance capture

`qeval run` records the resolved `engine.engine_version_pin` (from
`configs/engines/vllm_dgx.yaml`) and the live `/version` response from the
running server (`engine.json`), plus host-side `nvidia-smi` output
(`hardware.json`, `telemetry.jsonl`). It does not cross-check the running
server's actual installed package versions against `env.lock.yaml` — treat
that as a manual verification step until automated.
