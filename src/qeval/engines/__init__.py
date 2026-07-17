"""Engine adapter factory.

The single place that maps an ``engine.engine_kind`` config value to a
concrete adapter class — benchmarks and the run pipeline never import
``llama_cpp``/``vllm``/``mock`` directly (spec section 2.4).
"""

from __future__ import annotations

from pathlib import Path

from qeval.engines.base import EngineAdapter
from qeval.errors import ConfigError
from qeval.schemas import EngineSection


def build_engine_adapter(
    engine: EngineSection,
    run_dir: Path | None = None,
    mock_responses: dict[str, str] | None = None,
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
        )
    if engine.engine_kind == "vllm":
        from qeval.engines.vllm import VLLMAdapter

        return VLLMAdapter(
            endpoint=engine.endpoint,
            timeout_seconds=engine.request_timeout_seconds,
            api_model=engine.api_model,
            launch_managed=engine.launch_managed,
            engine_version_pin=engine.engine_version_pin,
        )
    if engine.engine_kind == "mlx_lm":
        from qeval.engines.mlx_lm import MLXLMAdapter

        return MLXLMAdapter(
            endpoint=engine.endpoint,
            timeout_seconds=engine.request_timeout_seconds,
            api_model=engine.api_model,
            launch_managed=engine.launch_managed,
            engine_version_pin=engine.engine_version_pin,
        )
    raise ConfigError(f"unknown engine_kind: {engine.engine_kind}")
