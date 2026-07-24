"""Engine adapter factory.

The single place that maps an ``engine.engine_kind`` config value to a
concrete adapter class — benchmarks and the run pipeline never import
``llama_cpp``/``vllm``/``mock`` directly (spec section 2.4).
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

from qeval.engines.base import EngineAdapter
from qeval.errors import ConfigError
from qeval.schemas import EngineSection


def render_launch_command(
    launch_args: list[str],
    *,
    model_path: str,
    context_length: int,
    concurrency: int,
    endpoint: str,
) -> list[str]:
    """Fill managed-launch placeholders from the resolved experiment so each
    condition of a sweep launches its OWN model. Supported tokens:
    ``{model_path}``, ``{ctx_size}``, ``{n_parallel}``, ``{host}``, ``{port}``.

    This is what makes a weight-quant sweep autonomous: the engine config is
    shared, but the model file, context length, and parallelism come from each
    resolved condition rather than being hardcoded in launch_args.

    ``{ctx_size}`` is the TOTAL KV budget = ``context_length * concurrency``,
    because llama.cpp's ``--ctx-size`` is shared across ``--parallel`` slots
    (each slot gets ``n_ctx / n_parallel``). Multiplying keeps each concurrent
    request's usable context at ``context_length`` — otherwise raising
    concurrency would silently shrink and truncate every request.
    """
    parsed = urlparse(endpoint)
    subs = {
        "{model_path}": str(model_path),
        "{ctx_size}": str(context_length * max(1, concurrency)),
        "{n_parallel}": str(concurrency),
        "{host}": parsed.hostname or "127.0.0.1",
        "{port}": str(parsed.port) if parsed.port else "",
    }
    rendered = []
    for arg in launch_args:
        for token, value in subs.items():
            arg = arg.replace(token, value)
        rendered.append(arg)
    return rendered


def build_engine_adapter(
    engine: EngineSection,
    run_dir: Path | None = None,
    mock_responses: dict[str, str] | None = None,
    concurrency: int = 1,
) -> EngineAdapter:
    if engine.engine_kind == "mock":
        from qeval.engines.mock import MockEngineAdapter

        return MockEngineAdapter(responses=mock_responses)
    if engine.engine_kind == "llama_cpp":
        from qeval.engines.llama_cpp import LlamaCppAdapter

        return LlamaCppAdapter(
            endpoint=engine.endpoint,
            timeout_seconds=engine.request_timeout_seconds,
            launch_managed=engine.launch_managed,
            launch_command=engine.launch_args or None,
            stdout_path=(run_dir / "engine_stdout.log") if run_dir else None,
            stderr_path=(run_dir / "engine_stderr.log") if run_dir else None,
            source_commit=engine.source_commit,
            concurrency=concurrency,
        )
    if engine.engine_kind == "vllm":
        from qeval.engines.vllm import VLLMAdapter

        return VLLMAdapter(
            endpoint=engine.endpoint,
            timeout_seconds=engine.request_timeout_seconds,
            api_model=engine.api_model,
            launch_managed=engine.launch_managed,
            engine_version_pin=engine.engine_version_pin,
            concurrency=concurrency,
        )
    if engine.engine_kind == "mlx_lm":
        from qeval.engines.mlx_lm import MLXLMAdapter

        return MLXLMAdapter(
            endpoint=engine.endpoint,
            timeout_seconds=engine.request_timeout_seconds,
            api_model=engine.api_model,
            launch_managed=engine.launch_managed,
            engine_version_pin=engine.engine_version_pin,
            concurrency=concurrency,
        )
    raise ConfigError(f"unknown engine_kind: {engine.engine_kind}")
