"""OpenAI-compatible judge provider.

Uses plain HTTP (httpx, a core dependency) against any OpenAI-compatible
``/chat/completions`` endpoint — no SDK is required for the smoke path. The API
key is read from the environment variable named in the judge config and is
never written to logs or provenance; only the variable's *name* is (spec
sections 2.6, 17).
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Sequence
from typing import Literal

import httpx

from qeval.judges.base import JudgeProvider
from qeval.judges.schemas import JudgeRequest, JudgeResponse, JudgeVerdict
from qeval.run import utc_now_iso


class MissingJudgeAPIKeyError(RuntimeError):
    pass


class OpenAICompatibleJudge(JudgeProvider):
    provider_id = "openai_compatible"

    def __init__(self, base_url: str, api_key_env_var: str, timeout_seconds: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key_env_var = api_key_env_var
        api_key = os.environ.get(api_key_env_var)
        if not api_key:
            raise MissingJudgeAPIKeyError(
                f"environment variable '{api_key_env_var}' is not set; the judge "
                "provider never reads keys from config files (spec section 2.6)"
            )
        self._api_key = api_key
        self._client = httpx.Client(timeout=timeout_seconds)

    def close(self) -> None:
        self._client.close()

    def judge(self, requests: Sequence[JudgeRequest]) -> Sequence[JudgeResponse]:
        return [self._judge_one(request) for request in requests]

    def _judge_one(self, request: JudgeRequest) -> JudgeResponse:
        provider_request_id = str(uuid.uuid4())
        prompt = (
            "You are grading a reasoning trace against a rubric. Respond with JSON only, "
            f"matching this schema exactly: {request.output_json_schema}\n\n"
            f"Problem:\n{request.problem}\n\n"
            f"Candidate trace:\n{request.candidate_trace}\n\n"
            f"Candidate final answer:\n{request.candidate_final_answer}\n\n"
            f"Reference answer:\n{request.reference_answer or '(none provided)'}"
        )
        payload = {
            "model": request.api_model,
            "temperature": request.temperature,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        try:
            response = self._client.post(
                f"{self.base_url}/chat/completions", json=payload, headers=headers
            )
            raw_response = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            return JudgeResponse(
                judge_request_id=request.judge_request_id,
                provider_request_id=provider_request_id,
                raw_response={},
                parsed=None,
                parsing_status="error",
                retry_history=[str(exc)],
                timestamp=utc_now_iso(),
            )

        model_identifier_returned = raw_response.get("model")
        usage = raw_response.get("usage", {})
        try:
            content = raw_response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            return JudgeResponse(
                judge_request_id=request.judge_request_id,
                provider_request_id=provider_request_id,
                raw_response=raw_response,
                parsed=None,
                parsing_status="refused",
                model_identifier_returned=model_identifier_returned,
                timestamp=utc_now_iso(),
            )

        import orjson

        status: Literal["ok", "malformed"]
        try:
            parsed = JudgeVerdict.model_validate(orjson.loads(content))
            status = "ok"
        except (orjson.JSONDecodeError, ValueError):
            parsed = None
            status = "malformed"

        return JudgeResponse(
            judge_request_id=request.judge_request_id,
            provider_request_id=provider_request_id,
            raw_response=raw_response,
            parsed=parsed,
            parsing_status=status,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            model_identifier_returned=model_identifier_returned,
            timestamp=utc_now_iso(),
        )
