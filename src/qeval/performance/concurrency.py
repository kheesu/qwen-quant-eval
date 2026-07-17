"""Concurrency sweeps (evaluation suite spec section 15.1): closed-loop —
a fixed batch of requests submitted together, measuring wall-clock and
requests/sec at each named concurrency level.

Known limitation: this measures what the *engine* does with a batch, but
``EngineAdapter.generate()`` for the HTTP-based adapters
(``openai_http.py``-backed llama.cpp/vLLM) currently sends requests
sequentially, not concurrently — see AGENTS.md. So today this sweep mostly
demonstrates the mock engine's (trivially parallel) behavior and the
llama.cpp/vLLM server's own internal batching, not true client-side
concurrency. Fixing that is a change to ``openai_http.py``, not to this
module.
"""

from __future__ import annotations

import time
import uuid
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from qeval.performance.workload import WorkloadSpec, build_requests
from qeval.run import utc_now_iso
from qeval.schemas import GenerationRequest, GenerationSection

if TYPE_CHECKING:
    from qeval.engines.base import EngineAdapter


class ConcurrencyLevelResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    concurrency: int
    requests_submitted: int
    requests_failed: int
    wall_time_seconds: float
    requests_per_second: float


class ConcurrencySweepReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    levels: list[ConcurrencyLevelResult] = Field(default_factory=list)


def run_concurrency_sweep(
    engine: EngineAdapter, base_spec: WorkloadSpec, concurrency_levels: list[int]
) -> ConcurrencySweepReport:
    results = []
    for level in concurrency_levels:
        spec = base_spec.model_copy(
            update={"concurrency": level, "warmup_count": 0, "measurement_count": level}
        )
        generation = GenerationSection(
            seed=0, max_output_tokens=spec.output_length_tokens, context_length=200000
        )
        payloads = build_requests(spec, example_id_prefix=f"conc-{level}")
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
        start = time.monotonic()
        responses = engine.generate(requests)
        elapsed = time.monotonic() - start
        failed = sum(1 for r in responses if r.error is not None)
        results.append(
            ConcurrencyLevelResult(
                concurrency=level,
                requests_submitted=len(requests),
                requests_failed=failed,
                wall_time_seconds=elapsed,
                requests_per_second=(len(requests) / elapsed) if elapsed > 0 else float("inf"),
            )
        )
    return ConcurrencySweepReport(levels=results)
