"""Telemetry collector interface.

A collector that cannot read a metric on the current platform must say so
explicitly, never omit the field silently (spec section 15.3).
"""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field


class TelemetrySample(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    timestamp: str
    source: str
    metrics: dict[str, float | int | bool | str | None] = Field(default_factory=dict)
    unavailable: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)


class TelemetryCollector(Protocol):
    source: str

    def is_available(self) -> bool: ...

    def sample(self) -> TelemetrySample: ...
