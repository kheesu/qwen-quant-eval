"""Latency measurement (evaluation suite spec sections 15.1, 15.2, 15.3).

Runs a :class:`WorkloadSpec` against any :class:`~qeval.engines.base.EngineAdapter`,
discards the warm-up repetitions, and reports p50/p95/p99 — separately for
end-to-end latency and time-to-first-token, never blended into one number
(spec 15.2: "do not aggregate prompt and decode throughput into one number").
"""

from __future__ import annotations

import statistics
import uuid
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from qeval.performance.workload import WorkloadSpec, build_requests
from qeval.run import utc_now_iso
from qeval.schemas import GenerationRequest, GenerationSection

if TYPE_CHECKING:
    from qeval.engines.base import EngineAdapter


class LatencyReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    warmup_count: int
    measurement_count: int
    failed_count: int
    latency_seconds_p50: float | None
    latency_seconds_p95: float | None
    latency_seconds_p99: float | None
    time_to_first_token_p50: float | None
    completion_tokens_per_request_mean: float | None
    raw_latencies_seconds: list[float] = Field(default_factory=list)


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(pct * (len(ordered) - 1))))
    return ordered[index]


def run_latency_benchmark(engine: EngineAdapter, spec: WorkloadSpec) -> LatencyReport:
    generation = GenerationSection(
        seed=0, max_output_tokens=spec.output_length_tokens, context_length=200000
    )
    payloads = build_requests(spec, example_id_prefix="perf")
    requests = [
        GenerationRequest(
            run_id="perf",
            request_id=str(uuid.uuid4()),
            example_id=str(p["example_id"]),
            repetition_index=0,
            seed=0,
            prompt=str(p["prompt"]),
            generation=generation,
            submitted_at=utc_now_iso(),
            content_hash="",
        )
        for p in payloads
    ]
    responses = engine.generate(requests)
    measured = responses[spec.warmup_count :]

    latencies = [r.latency_seconds for r in measured if r.error is None]
    ttfts = [
        r.time_to_first_token_seconds for r in measured if r.time_to_first_token_seconds is not None
    ]
    completion_tokens = [r.completion_tokens for r in measured if r.completion_tokens is not None]
    failed = sum(1 for r in measured if r.error is not None)

    return LatencyReport(
        warmup_count=spec.warmup_count,
        measurement_count=len(measured),
        failed_count=failed,
        latency_seconds_p50=_percentile(latencies, 0.50) if latencies else None,
        latency_seconds_p95=_percentile(latencies, 0.95) if latencies else None,
        latency_seconds_p99=_percentile(latencies, 0.99) if latencies else None,
        time_to_first_token_p50=_percentile(ttfts, 0.50) if ttfts else None,
        completion_tokens_per_request_mean=statistics.mean(completion_tokens)
        if completion_tokens
        else None,
        raw_latencies_seconds=latencies,
    )
