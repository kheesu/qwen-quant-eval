"""Reusable OpenAI-compatible HTTP transport, shared by the llama.cpp and vLLM
adapters (spec section 9.3). Engine-specific code stays in llama_cpp.py /
vllm.py — this module only knows how to speak the wire protocol.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx

from qeval.hashing import sha256_config
from qeval.run import utc_now_iso
from qeval.schemas import GenerationRequest, GenerationResponse, ResponseError

MAX_RETRIES = 3
BACKOFF_BASE_SECONDS = 0.5


def concurrent_map(
    fn: Callable[[GenerationRequest], GenerationResponse],
    requests: Sequence[GenerationRequest],
    concurrency: int,
) -> list[GenerationResponse]:
    """Apply ``fn`` to each request, up to ``concurrency`` in flight at once,
    preserving input order. ``httpx.Client`` is safe to share across threads, so
    this is how an adapter turns a server's ``--parallel`` slots into actual
    throughput (a plain list comprehension keeps only one request in flight and
    leaves the other slots idle). Falls back to a sequential loop at
    concurrency<=1.
    """
    if concurrency <= 1 or len(requests) <= 1:
        return [fn(req) for req in requests]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(fn, requests))


class OpenAIHTTPTransport:
    """Non-streaming chat-completion transport with bounded retry on
    connection-level failures only. A response that has begun (i.e. any HTTP
    response was received) is never retried — retrying after partial output
    could duplicate side effects on the engine."""

    def __init__(
        self,
        base_url: str,
        timeout_seconds: float,
        api_key: str | None = None,
        repetition_penalty_key: str = "repetition_penalty",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._client = httpx.Client(timeout=timeout_seconds)
        self._api_key = api_key
        # top_k/min_p/repetition-penalty are extensions, not OpenAI fields, and
        # the servers disagree on the spelling: llama.cpp parses `repeat_penalty`
        # (tools/server/server-schema.cpp), vLLM parses `repetition_penalty`.
        # Sending the wrong one is silently ignored, so the adapter picks.
        self._repetition_penalty_key = repetition_penalty_key

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OpenAIHTTPTransport:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def get(self, path: str) -> httpx.Response:
        return self._client.get(f"{self.base_url}{path}", headers=self._headers())

    def _post_with_retry(
        self, path: str, payload: dict[str, Any]
    ) -> tuple[httpx.Response | None, ResponseError | None]:
        """POST with the same bounded-retry policy chat_completion uses:
        retry connection-level failures only; never retry once any HTTP
        response (or a read timeout) has occurred."""
        attempt = 0
        while attempt < MAX_RETRIES:
            attempt += 1
            try:
                return (
                    self._client.post(
                        f"{self.base_url}{path}", json=payload, headers=self._headers()
                    ),
                    None,
                )
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                if attempt >= MAX_RETRIES:
                    return None, ResponseError(
                        type="connection_error", message=str(exc), retryable=True
                    )
                time.sleep(BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)))
            except httpx.TimeoutException as exc:
                return None, ResponseError(type="timeout", message=str(exc), retryable=False)
        return None, ResponseError(
            type="connection_error", message="retries exhausted", retryable=True
        )

    def post_json(
        self, path: str, payload: dict[str, Any]
    ) -> tuple[dict[str, Any], ResponseError | None]:
        """Generic JSON POST for engine-native endpoints (e.g. llama.cpp
        /completion, /tokenize). Returns the parsed body and an error, never
        raising — the caller (a fidelity provider) decides how to handle it."""
        response, error = self._post_with_retry(path, payload)
        if error is not None or response is None:
            return {}, error
        if response.status_code >= 400:
            return {}, ResponseError(
                type="http_error",
                message=f"HTTP {response.status_code}: {response.text[:500]}",
                retryable=False,
            )
        try:
            body: dict[str, Any] = response.json()
        except ValueError as exc:
            return {}, ResponseError(type="malformed_response", message=str(exc), retryable=False)
        return body, None

    def completion(
        self,
        *,
        model: str,
        prompt: str | list[int],
        max_tokens: int,
        temperature: float = 0.0,
        seed: int | None = None,
        logprobs: int | None = None,
        echo: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], ResponseError | None]:
        """Non-chat /completions call for teacher-forced scoring. Returns the raw
        body + error (not a GenerationResponse — this is not a benchmark
        generation). ``extra`` carries engine-specific keys such as vLLM's
        ``prompt_logprops``/``prompt_logprobs``."""
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if seed is not None:
            payload["seed"] = seed
        if logprobs is not None:
            payload["logprobs"] = logprobs
        if echo:
            payload["echo"] = True
        if extra:
            payload.update(extra)
        return self.post_json("/completions", payload)

    def chat_completion(self, request: GenerationRequest, model: str) -> GenerationResponse:
        engine_request_id = str(uuid.uuid4())
        payload: dict[str, Any] = {
            "model": model,
            "messages": [m.model_dump() for m in (request.messages or [])],
            "temperature": request.generation.temperature,
            "top_p": request.generation.top_p,
            "max_tokens": request.generation.max_output_tokens,
            "seed": request.seed,
        }
        gen = request.generation
        for key, value in (
            ("top_k", gen.top_k),
            ("min_p", gen.min_p),
            ("presence_penalty", gen.presence_penalty),
            ("frequency_penalty", gen.frequency_penalty),
            (self._repetition_penalty_key, gen.repetition_penalty),
        ):
            if value is not None:
                payload[key] = value
        if request.generation.stop:
            payload["stop"] = request.generation.stop
        # llama.cpp per-request thinking budget (no server relaunch needed).
        # Only sent when explicitly configured, so engines that don't know the
        # field are unaffected.
        if request.generation.reasoning_budget_tokens is not None:
            payload["reasoning_budget_tokens"] = request.generation.reasoning_budget_tokens

        started_at = utc_now_iso()
        start_perf = time.perf_counter()
        raw_response: dict[str, Any] = {}
        error: ResponseError | None = None
        text = ""
        reasoning_text: str | None = None
        finish_reason = None
        prompt_tokens = completion_tokens = total_tokens = None

        attempt = 0
        response: httpx.Response | None = None
        while attempt < MAX_RETRIES:
            attempt += 1
            try:
                response = self._client.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=self._headers(),
                )
                break
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                if attempt >= MAX_RETRIES:
                    error = ResponseError(type="connection_error", message=str(exc), retryable=True)
                    break
                time.sleep(BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)))
            except httpx.TimeoutException as exc:
                # A read timeout means a response may already be in flight server-side;
                # do not retry, per section 9.3.
                error = ResponseError(type="timeout", message=str(exc), retryable=False)
                break

        if response is not None:
            raw_response = {"status_code": response.status_code}
            try:
                body = response.json()
                raw_response["body"] = body
            except ValueError:
                raw_response["body"] = {"non_json_text": response.text}
                body = {}
            if response.status_code >= 400:
                error = ResponseError(
                    type="http_error",
                    message=f"HTTP {response.status_code}: {response.text[:500]}",
                    retryable=False,
                )
            else:
                try:
                    choice = body["choices"][0]
                    message = choice["message"]
                    text = message["content"] or ""
                    # Reasoning models (Qwen3.6 et al.) emit chain-of-thought in a
                    # SEPARATE channel; llama.cpp/vLLM surface it as
                    # ``reasoning_content``. Capture it verbatim: it is the primary
                    # artifact for trace analysis (project map Sections H/I), and
                    # without it a response truncated mid-thought looks empty.
                    # Deliberately NOT merged into ``text`` — scoring must only see
                    # what the model actually committed as its answer.
                    reasoning_text = message.get("reasoning_content") or None
                    finish_reason = choice.get("finish_reason")
                    usage = body.get("usage", {})
                    prompt_tokens = usage.get("prompt_tokens")
                    completion_tokens = usage.get("completion_tokens")
                    total_tokens = usage.get("total_tokens")
                except (KeyError, IndexError, TypeError) as exc:
                    error = ResponseError(
                        type="malformed_response",
                        message=f"could not parse OpenAI-compatible response: {exc}",
                        retryable=False,
                    )

        completed_at = utc_now_iso()
        latency_seconds = time.perf_counter() - start_perf

        return GenerationResponse(
            request_id=request.request_id,
            engine_request_id=engine_request_id,
            text=text,
            reasoning_text=reasoning_text,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            started_at=started_at,
            first_token_at=None,
            completed_at=completed_at,
            latency_seconds=latency_seconds,
            time_to_first_token_seconds=None,
            raw_response=raw_response,
            error=error,
            content_hash=sha256_config({"text": text, "finish_reason": finish_reason}),
        )
