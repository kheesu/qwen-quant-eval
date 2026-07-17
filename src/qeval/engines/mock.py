"""In-process deterministic mock engine.

Used by the smoke experiment and unit/integration tests so the full run
pipeline can be exercised without a real model or GPU (spec section 23: "the
initial smoke configuration may use the mock engine"). It implements the same
:class:`~qeval.engines.base.EngineAdapter` interface as the real adapters, so
switching an experiment to llama.cpp or vLLM requires only a config change.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from qeval.engines.base import EngineInspection, HealthStatus
from qeval.engines.capabilities import EngineCapabilities
from qeval.hashing import sha256_config
from qeval.run import utc_now_iso
from qeval.schemas import GenerationResponse

if TYPE_CHECKING:
    from qeval.schemas import GenerationRequest

MOCK_ENGINE_VERSION = "qeval-mock-1"


class MockEngineAdapter:
    """Returns a canned response per example_id, falling back to a fixed
    deterministic echo. Never calls the network."""

    def __init__(
        self,
        responses: dict[str, str] | None = None,
        sequences: dict[str, list[str]] | None = None,
        simulated_latency_seconds: float = 0.0,
    ) -> None:
        self.responses = responses or {}
        # Turn-sequenced scripted responses, for multi-turn callers like the
        # reference tool loop: each call for a given example_id pops the next
        # entry, falling back to `responses`/the echo default once exhausted.
        self._sequences: dict[str, list[str]] = {k: list(v) for k, v in (sequences or {}).items()}
        self.simulated_latency_seconds = simulated_latency_seconds

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            chat_completion=True,
            text_completion=True,
            log_probabilities=False,
            seed_control=True,
            json_schema_constraints=False,
            tool_calls=False,
            mtp=False,
            kv_cache_selection=False,
            managed_launch=False,
            streaming=False,
            concurrent_requests=True,
        )

    def inspect(self) -> EngineInspection:
        return EngineInspection(
            engine_kind="mock",
            version=MOCK_ENGINE_VERSION,
            endpoint="mock://local",
        )

    def healthcheck(self) -> HealthStatus:
        return HealthStatus(
            healthy=True, checked_at=utc_now_iso(), detail="mock engine is always healthy"
        )

    def generate(self, requests: list[GenerationRequest]) -> list[GenerationResponse]:
        results = []
        for request in requests:
            started_at = utc_now_iso()
            if self.simulated_latency_seconds:
                time.sleep(self.simulated_latency_seconds)
            text = None
            queue = self._sequences.get(request.example_id)
            if queue:
                text = queue.pop(0)
            if text is None:
                text = self.responses.get(request.example_id)
            if text is None:
                last_user = ""
                for message in reversed(request.messages or []):
                    if message.role == "user":
                        last_user = message.content
                        break
                text = f"[mock-echo] {last_user}"
            completed_at = utc_now_iso()
            results.append(
                GenerationResponse(
                    request_id=request.request_id,
                    engine_request_id=f"mock-{request.request_id}",
                    text=text,
                    finish_reason="stop",
                    prompt_tokens=sum(
                        len((m.content or "").split()) for m in (request.messages or [])
                    ),
                    completion_tokens=len(text.split()),
                    total_tokens=None,
                    started_at=started_at,
                    first_token_at=None,
                    completed_at=completed_at,
                    latency_seconds=self.simulated_latency_seconds,
                    time_to_first_token_seconds=None,
                    raw_response={"mock": True, "text": text},
                    error=None,
                    content_hash=sha256_config({"text": text, "finish_reason": "stop"}),
                )
            )
        return results

    def start(self) -> None:
        return

    def stop(self) -> None:
        return
