"""MLX-LM engine adapter (Apple Silicon / Mac Studio unified memory).

Speaks to an ``mlx_lm.server`` process over its OpenAI-compatible HTTP API,
started separately via ``infra/mlx_lm/run_server.sh`` (a pinned ``uv``
environment — see infra/mlx_lm/README.md). Managed (harness-started) launch is
deliberately not implemented, matching the vLLM adapter.

Honesty note (AGENTS.md): this adapter has NOT been validated against a real
``mlx_lm.server`` on Apple Silicon — infra/mlx_lm/env.lock.yaml records
``validated_on_hardware: false``. The health/inspect endpoint choices below
follow the OpenAI-compatible surface mlx_lm.server exposes (``/v1/models``,
``/health``) but should be re-checked on hardware before any result is
described as validated.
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


class MLXLMAdapter:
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
                "MLX-LM managed launch is not implemented in this harness. Start the "
                "server with `./infra/mlx_lm/run_server.sh` and set "
                "engine.launch_managed: false."
            )
        # Like the vLLM adapter, the configured endpoint already includes the
        # OpenAI-compatible ``/v1`` prefix (mlx_lm.server serves /v1/*).
        self.endpoint = endpoint.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.api_model = api_model
        self.engine_version_pin = engine_version_pin
        self.concurrency = max(1, concurrency)
        self._transport = OpenAIHTTPTransport(
            base_url=f"{self.endpoint}", timeout_seconds=timeout_seconds
        )

    def capabilities(self) -> EngineCapabilities:
        # mlx_lm.server is a single-process, serial server: it does not fan out
        # concurrent requests, so concurrent_requests is declared false so the
        # capability gate rejects concurrency>1 rather than silently serializing.
        # It also has no multi-token-prediction path and no managed launch here.
        return EngineCapabilities(
            chat_completion=True,
            text_completion=True,
            log_probabilities=True,
            seed_control=True,
            json_schema_constraints=False,
            tool_calls=False,
            mtp=False,
            kv_cache_selection=False,
            managed_launch=False,
            streaming=True,
            concurrent_requests=False,
        )

    def inspect(self) -> EngineInspection:
        # mlx_lm.server does not report its own package version over HTTP. The
        # only stable identity signal is the /v1/models listing plus the pinned
        # engine_version_pin. Fail closed (spec 2.7) if neither is available.
        extra: dict[str, Any] = {}
        try:
            response = httpx.get(f"{self.endpoint}/models", timeout=self.timeout_seconds)
            if response.status_code == 200:
                extra["models_response"] = response.json()
        except httpx.HTTPError as exc:
            extra["models_error"] = str(exc)
        version = self.engine_version_pin
        if version is None and "models_response" not in extra:
            raise VersionUnknownError(
                "MLX-LM engine version could not be determined: mlx_lm.server exposes "
                "no version endpoint, engine_version_pin is unset, and /v1/models was "
                "unreachable (spec section 2.7: fail closed)."
            )
        return EngineInspection(
            engine_kind="mlx_lm",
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
            "MLXLMAdapter.start() should never be called: launch_managed is not supported"
        )

    def stop(self) -> None:
        return

    def close(self) -> None:
        self._transport.close()
