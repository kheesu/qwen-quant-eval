"""Common engine adapter interface.

Benchmarks call only this interface — never engine-specific launch or
transport code (spec section 2.4, 9.1).
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from qeval.engines.capabilities import EngineCapabilities
from qeval.schemas import GenerationRequest, GenerationResponse


class EngineInspection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    engine_kind: str
    version: str | None
    source_commit: str | None = None
    version_pin: str | None = None
    endpoint: str
    launch_command: list[str] | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class HealthStatus(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    healthy: bool
    checked_at: str
    detail: str = ""


@runtime_checkable
class EngineAdapter(Protocol):
    def capabilities(self) -> EngineCapabilities: ...

    def inspect(self) -> EngineInspection: ...

    def healthcheck(self) -> HealthStatus: ...

    def generate(self, requests: list[GenerationRequest]) -> list[GenerationResponse]: ...

    def start(self) -> None:
        """Start a managed engine process. No-op for unmanaged engines."""

    def stop(self) -> None:
        """Stop a managed engine process. Must never terminate an engine this
        adapter did not start (spec section 9.4)."""
