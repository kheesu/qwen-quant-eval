"""Unit tests for the MLX-LM engine adapter (no server required).

Covers capability declarations, the factory wiring, and the fail-closed
inspect() behavior. Network round-trips are covered in
tests/integration/test_mlx_lm_engine.py.
"""

from __future__ import annotations

import pytest

from qeval.engines import build_engine_adapter
from qeval.engines.mlx_lm import MLXLMAdapter
from qeval.errors import VersionUnknownError
from qeval.schemas import EngineSection


def test_capabilities_declared_accurately() -> None:
    caps = MLXLMAdapter(
        endpoint="http://127.0.0.1:8080/v1", timeout_seconds=5, api_model="m"
    ).capabilities()
    assert caps.chat_completion is True
    assert caps.seed_control is True
    assert caps.streaming is True
    # mlx_lm.server is serial and has no MTP / managed-launch path here.
    assert caps.concurrent_requests is False
    assert caps.mtp is False
    assert caps.managed_launch is False


def test_factory_builds_mlx_adapter() -> None:
    section = EngineSection(
        manifest_id="mlx-lm-metal",
        engine_kind="mlx_lm",
        endpoint="http://127.0.0.1:8080/v1",
        api_model="qwen3.6-27b",
        engine_version_pin="mlx-lm==0.31.3",
    )
    adapter = build_engine_adapter(section)
    assert isinstance(adapter, MLXLMAdapter)


def test_managed_launch_is_rejected() -> None:
    with pytest.raises(NotImplementedError):
        MLXLMAdapter(
            endpoint="http://127.0.0.1:8080/v1",
            timeout_seconds=5,
            api_model="m",
            launch_managed=True,
        )


def test_inspect_fails_closed_without_pin_or_reachable_server() -> None:
    # Unreachable endpoint + no version pin: nothing to report -> fail closed.
    adapter = MLXLMAdapter(
        endpoint="http://127.0.0.1:1/v1",  # nothing listening
        timeout_seconds=1,
        api_model="m",
        engine_version_pin=None,
    )
    with pytest.raises(VersionUnknownError):
        adapter.inspect()


def test_inspect_uses_version_pin_when_server_unreachable() -> None:
    # With a pin, inspect() succeeds even if the models probe can't reach a
    # server — the pin is the version of record for mlx_lm.server.
    adapter = MLXLMAdapter(
        endpoint="http://127.0.0.1:1/v1",
        timeout_seconds=1,
        api_model="m",
        engine_version_pin="mlx-lm==0.31.3",
    )
    inspection = adapter.inspect()
    assert inspection.engine_kind == "mlx_lm"
    assert inspection.version == "mlx-lm==0.31.3"
    assert inspection.version_pin == "mlx-lm==0.31.3"
