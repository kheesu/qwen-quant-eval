"""vLLM engine adapter.

Speaks to a vLLM OpenAI-compatible server, normally started separately via
``infra/vllm/compose.yaml`` (spec sections 9.4, 11). Managed (harness-started)
launch is explicitly deferred — see infra/vllm/README.md.
"""

from __future__ import annotations

from typing import Any

import httpx

from qeval.engines.base import EngineInspection, HealthStatus
from qeval.engines.capabilities import EngineCapabilities
from qeval.engines.openai_http import OpenAIHTTPTransport, concurrent_map
from qeval.errors import EngineError, VersionUnknownError
from qeval.run import utc_now_iso
from qeval.schemas import GenerationRequest, GenerationResponse


class VLLMAdapter:
    def __init__(
        self,
        endpoint: str,
        timeout_seconds: float,
        api_model: str,
        launch_managed: bool = False,
        engine_version_pin: str | None = None,
        concurrency: int = 1,
    ) -> None:
        if launch_managed:
            raise NotImplementedError(
                "vLLM managed launch is not implemented in this harness. Start the "
                "server with `./infra/vllm/run_server.sh` and set "
                "engine.launch_managed: false (spec section 9.4 defers vLLM managed launch)."
            )
        self.endpoint = endpoint.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.api_model = api_model
        self.engine_version_pin = engine_version_pin
        self.concurrency = max(1, concurrency)
        self._transport = OpenAIHTTPTransport(
            base_url=f"{self.endpoint}", timeout_seconds=timeout_seconds
        )

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            chat_completion=True,
            text_completion=True,
            log_probabilities=True,
            seed_control=True,
            json_schema_constraints=True,
            tool_calls=True,
            mtp=False,
            kv_cache_selection=True,
            managed_launch=False,
            streaming=True,
            concurrent_requests=True,
        )

    def inspect(self) -> EngineInspection:
        extra: dict[str, Any] = {}
        version: str | None = None
        try:
            response = httpx.get(f"{self.endpoint}/version", timeout=self.timeout_seconds)
            if response.status_code == 200:
                body = response.json()
                extra["version_response"] = body
                version = body.get("version")
        except httpx.HTTPError as exc:
            raise VersionUnknownError(
                f"could not reach vLLM /version endpoint at {self.endpoint}: {exc}"
            ) from exc
        if version is None:
            raise VersionUnknownError(
                "vLLM engine version could not be determined from /version "
                "(spec section 2.7: fail closed)"
            )
        return EngineInspection(
            engine_kind="vllm",
            version=version,
            version_pin=self.engine_version_pin,
            endpoint=self.endpoint,
            extra=extra,
        )

    def healthcheck(self) -> HealthStatus:
        try:
            response = httpx.get(f"{self.endpoint}/health", timeout=self.timeout_seconds)
            healthy = response.status_code == 200
            detail = response.text[:200]
        except httpx.HTTPError as exc:
            healthy = False
            detail = str(exc)
        return HealthStatus(healthy=healthy, checked_at=utc_now_iso(), detail=detail)

    def generate(self, requests: list[GenerationRequest]) -> list[GenerationResponse]:
        return concurrent_map(
            lambda req: self._transport.chat_completion(req, model=self.api_model),
            requests,
            self.concurrency,
        )

    def start(self) -> None:
        raise EngineError(
            "VLLMAdapter.start() should never be called: launch_managed is not supported"
        )

    def stop(self) -> None:
        return

    def close(self) -> None:
        self._transport.close()
