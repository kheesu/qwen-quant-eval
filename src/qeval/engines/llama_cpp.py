"""llama.cpp server engine adapter.

Speaks to a running ``llama-server`` process over its OpenAI-compatible HTTP
API. Managed launch starts ``llama-server`` as a subprocess built from
``infra/llama_cpp`` (spec sections 9.4, 10).
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

from qeval.engines.base import EngineInspection, HealthStatus
from qeval.engines.capabilities import EngineCapabilities
from qeval.engines.openai_http import OpenAIHTTPTransport, concurrent_map
from qeval.errors import EngineError, VersionUnknownError
from qeval.run import utc_now_iso
from qeval.schemas import GenerationRequest, GenerationResponse


class LlamaCppAdapter:
    def __init__(
        self,
        endpoint: str,
        timeout_seconds: float,
        launch_managed: bool = False,
        launch_command: list[str] | None = None,
        stdout_path: Path | None = None,
        stderr_path: Path | None = None,
        source_commit: str | None = None,
        health_timeout_seconds: float = 60.0,
        concurrency: int = 1,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.launch_managed = launch_managed
        self.launch_command = launch_command or []
        self.concurrency = max(1, concurrency)
        self.stdout_path = stdout_path
        self.stderr_path = stderr_path
        self.source_commit = source_commit
        self.health_timeout_seconds = health_timeout_seconds
        self._transport = OpenAIHTTPTransport(
            base_url=f"{self.endpoint}/v1",
            timeout_seconds=timeout_seconds,
            repetition_penalty_key="repeat_penalty",
        )
        self._process: subprocess.Popen[bytes] | None = None

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            chat_completion=True,
            text_completion=True,
            log_probabilities=True,
            seed_control=True,
            json_schema_constraints=True,
            tool_calls=False,
            mtp=False,
            kv_cache_selection=True,
            managed_launch=True,
            streaming=True,
            concurrent_requests=True,
        )

    def inspect(self) -> EngineInspection:
        extra: dict[str, Any] = {}
        version: str | None = None
        try:
            response = httpx.get(f"{self.endpoint}/props", timeout=self.timeout_seconds)
            if response.status_code == 200:
                props = response.json()
                extra["props"] = props
                build_info = props.get("build_info") or props.get("default_generation_settings")
                if isinstance(build_info, str):
                    version = build_info
        except httpx.HTTPError as exc:
            raise VersionUnknownError(
                f"could not reach llama.cpp /props endpoint at {self.endpoint}: {exc}"
            ) from exc
        if version is None and self.source_commit is None:
            raise VersionUnknownError(
                "llama.cpp engine version could not be determined from /props and no "
                "source_commit was supplied (spec section 2.7: fail closed)"
            )
        return EngineInspection(
            engine_kind="llama_cpp",
            version=version,
            source_commit=self.source_commit,
            endpoint=self.endpoint,
            launch_command=self.launch_command or None,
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
            lambda req: self._transport.chat_completion(req, model="local"),
            requests,
            self.concurrency,
        )

    def start(self) -> None:
        if not self.launch_managed:
            return
        if not self.launch_command:
            raise EngineError("launch_managed=true but no launch_command was supplied")
        stdout = self.stdout_path.open("wb") if self.stdout_path else subprocess.DEVNULL
        stderr = self.stderr_path.open("wb") if self.stderr_path else subprocess.DEVNULL
        self._process = subprocess.Popen(  # noqa: S603
            self.launch_command, stdout=stdout, stderr=stderr
        )
        deadline = time.monotonic() + self.health_timeout_seconds
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise EngineError(
                    f"llama.cpp server process exited during startup with code "
                    f"{self._process.returncode}; see {self.stdout_path}, {self.stderr_path}"
                )
            if self.healthcheck().healthy:
                return
            time.sleep(1.0)
        self.stop()
        raise EngineError(
            f"llama.cpp server did not become healthy within {self.health_timeout_seconds}s"
        )

    def stop(self) -> None:
        if self._process is None:
            return
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self._process.kill()
        self._process = None

    def close(self) -> None:
        self._transport.close()
