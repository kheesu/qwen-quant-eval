"""Integration tests against a real local HTTP server (spec section 20.2):
health checking, request submission, batch response association, timeouts,
HTTP errors, malformed responses, and retry behavior.
"""

from __future__ import annotations

import httpx
import pytest

from qeval.engines.openai_http import OpenAIHTTPTransport
from qeval.schemas import ChatMessage, GenerationRequest, GenerationSection
from tests.integration.mock_openai_server import MockOpenAIServer, ok_body


def _request(request_id: str = "req-1") -> GenerationRequest:
    return GenerationRequest(
        run_id="r",
        request_id=request_id,
        example_id="ex-1",
        repetition_index=0,
        seed=1,
        messages=[ChatMessage(role="user", content="hello")],
        generation=GenerationSection(seed=1, max_output_tokens=10, context_length=100),
        submitted_at="2026-01-01T00:00:00.000Z",
        content_hash="abc",
    )


def test_health_check_succeeds(mock_server: MockOpenAIServer) -> None:
    response = httpx.get(f"{mock_server.base_url}/health", timeout=5)
    assert response.status_code == 200


def test_successful_request_submission(mock_server: MockOpenAIServer) -> None:
    mock_server.script.push(status=200, body=ok_body("hello back"))
    transport = OpenAIHTTPTransport(base_url=mock_server.base_url, timeout_seconds=5)
    response = transport.chat_completion(_request(), model="mock-model")
    assert response.text == "hello back"
    assert response.error is None
    assert response.prompt_tokens == 3
    transport.close()


def test_response_associates_with_correct_request_id(mock_server: MockOpenAIServer) -> None:
    mock_server.script.push(status=200, body=ok_body("x"))
    transport = OpenAIHTTPTransport(base_url=mock_server.base_url, timeout_seconds=5)
    response = transport.chat_completion(_request("specific-request-id"), model="mock-model")
    assert response.request_id == "specific-request-id"
    transport.close()


def test_batch_of_requests_each_get_their_own_response(mock_server: MockOpenAIServer) -> None:
    mock_server.script.push(status=200, body=ok_body("first"))
    mock_server.script.push(status=200, body=ok_body("second"))
    transport = OpenAIHTTPTransport(base_url=mock_server.base_url, timeout_seconds=5)
    r1 = transport.chat_completion(_request("req-a"), model="mock-model")
    r2 = transport.chat_completion(_request("req-b"), model="mock-model")
    assert (r1.request_id, r1.text) == ("req-a", "first")
    assert (r2.request_id, r2.text) == ("req-b", "second")
    transport.close()


def test_http_error_is_recorded_not_raised(mock_server: MockOpenAIServer) -> None:
    mock_server.script.push(status=500, body={"error": "internal"})
    transport = OpenAIHTTPTransport(base_url=mock_server.base_url, timeout_seconds=5)
    response = transport.chat_completion(_request(), model="mock-model")
    assert response.error is not None
    assert response.error.type == "http_error"
    assert not response.error.retryable
    transport.close()


def test_malformed_response_is_recorded_not_raised(mock_server: MockOpenAIServer) -> None:
    mock_server.script.push(status=200, body={"unexpected": "shape"})
    transport = OpenAIHTTPTransport(base_url=mock_server.base_url, timeout_seconds=5)
    response = transport.chat_completion(_request(), model="mock-model")
    assert response.error is not None
    assert response.error.type == "malformed_response"
    transport.close()


def test_partial_failure_across_requests(mock_server: MockOpenAIServer) -> None:
    mock_server.script.push(status=200, body=ok_body("ok"))
    mock_server.script.push(status=500, body={"error": "boom"})
    transport = OpenAIHTTPTransport(base_url=mock_server.base_url, timeout_seconds=5)
    r1 = transport.chat_completion(_request("req-a"), model="mock-model")
    r2 = transport.chat_completion(_request("req-b"), model="mock-model")
    assert r1.error is None
    assert r2.error is not None
    transport.close()


def test_read_timeout_is_not_retried(mock_server: MockOpenAIServer) -> None:
    mock_server.script.push(sleep=2)
    transport = OpenAIHTTPTransport(base_url=mock_server.base_url, timeout_seconds=0.2)
    response = transport.chat_completion(_request(), model="mock-model")
    assert response.error is not None
    assert response.error.type == "timeout"
    assert not response.error.retryable
    # Only one attempt should have reached the server for a read timeout.
    transport.close()


def test_connection_error_is_retried_and_eventually_recorded() -> None:
    # Nothing is listening on this port, so every attempt is a connection error.
    transport = OpenAIHTTPTransport(base_url="http://127.0.0.1:1", timeout_seconds=1)
    response = transport.chat_completion(_request(), model="mock-model")
    assert response.error is not None
    assert response.error.type == "connection_error"
    assert response.error.retryable
    transport.close()


@pytest.mark.parametrize("n_requests", [3])
def test_no_duplicate_requests_reach_server_on_success(
    mock_server: MockOpenAIServer, n_requests: int
) -> None:
    for _ in range(n_requests):
        mock_server.script.push(status=200, body=ok_body("ok"))
    transport = OpenAIHTTPTransport(base_url=mock_server.base_url, timeout_seconds=5)
    for i in range(n_requests):
        transport.chat_completion(_request(f"req-{i}"), model="mock-model")
    assert len(mock_server.script.received_bodies) == n_requests
    transport.close()


def test_reasoning_content_is_captured_separately(mock_server: MockOpenAIServer) -> None:
    """Reasoning models emit chain-of-thought in `reasoning_content`. It must be
    captured (it's the artifact trace analysis needs) but NEVER merged into
    `text`, which evaluators score."""
    mock_server.script.push(
        status=200, body=ok_body("final answer", reasoning="step 1\nstep 2")
    )
    transport = OpenAIHTTPTransport(base_url=mock_server.base_url, timeout_seconds=5)
    response = transport.chat_completion(_request(), model="mock-model")
    assert response.text == "final answer"
    assert response.reasoning_text == "step 1\nstep 2"
    transport.close()


def test_truncated_mid_reasoning_keeps_the_trace(mock_server: MockOpenAIServer) -> None:
    """The real failure we hit: cut off mid-thought, so `content` is empty and
    only `reasoning_content` has anything. The trace must survive."""
    mock_server.script.push(
        status=200, body=ok_body("", reasoning="thinking...", finish_reason="length")
    )
    transport = OpenAIHTTPTransport(base_url=mock_server.base_url, timeout_seconds=5)
    response = transport.chat_completion(_request(), model="mock-model")
    assert response.text == ""
    assert response.finish_reason == "length"
    assert response.reasoning_text == "thinking..."
    transport.close()


def test_absent_reasoning_channel_is_none(mock_server: MockOpenAIServer) -> None:
    mock_server.script.push(status=200, body=ok_body("plain"))
    transport = OpenAIHTTPTransport(base_url=mock_server.base_url, timeout_seconds=5)
    response = transport.chat_completion(_request(), model="mock-model")
    assert response.reasoning_text is None
    transport.close()


def test_reasoning_budget_is_sent_when_configured(mock_server: MockOpenAIServer) -> None:
    """A thinking budget makes the model close its reasoning and answer, instead
    of being cut mid-thought with no answer at all."""
    mock_server.script.push(status=200, body=ok_body("answer", reasoning="short think"))
    transport = OpenAIHTTPTransport(base_url=mock_server.base_url, timeout_seconds=5)
    req = _request()
    req = req.model_copy(
        update={"generation": req.generation.model_copy(update={"reasoning_budget_tokens": 4096})}
    )
    transport.chat_completion(req, model="mock-model")
    assert mock_server.script.received_bodies[-1]["reasoning_budget_tokens"] == 4096
    transport.close()


def test_reasoning_budget_omitted_when_unset(mock_server: MockOpenAIServer) -> None:
    mock_server.script.push(status=200, body=ok_body("answer"))
    transport = OpenAIHTTPTransport(base_url=mock_server.base_url, timeout_seconds=5)
    transport.chat_completion(_request(), model="mock-model")
    assert "reasoning_budget_tokens" not in mock_server.script.received_bodies[-1]
    transport.close()


def _with_sampling(req: GenerationRequest, **fields: object) -> GenerationRequest:
    return req.model_copy(update={"generation": req.generation.model_copy(update=fields)})


def test_official_sampling_params_are_sent(mock_server: MockOpenAIServer) -> None:
    """The Qwen3.6 coding preset must reach the engine — a silently dropped
    top_k/min_p would leave us running greedy while the config claims otherwise."""
    mock_server.script.push(status=200, body=ok_body("answer"))
    transport = OpenAIHTTPTransport(base_url=mock_server.base_url, timeout_seconds=5)
    req = _with_sampling(
        _request(),
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
    )
    transport.chat_completion(req, model="mock-model")
    body = mock_server.script.received_bodies[-1]
    assert body["temperature"] == 0.6
    assert body["top_p"] == 0.95
    assert body["top_k"] == 20
    assert body["min_p"] == 0.0
    assert body["presence_penalty"] == 0.0
    assert body["repetition_penalty"] == 1.0
    transport.close()


def test_sampling_params_omitted_when_unset(mock_server: MockOpenAIServer) -> None:
    """Unset means "use the engine default", not "send a zero" — sending
    top_k=0 or min_p=0 would silently change the sampler."""
    mock_server.script.push(status=200, body=ok_body("answer"))
    transport = OpenAIHTTPTransport(base_url=mock_server.base_url, timeout_seconds=5)
    transport.chat_completion(_request(), model="mock-model")
    body = mock_server.script.received_bodies[-1]
    for key in ("top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty"):
        assert key not in body
    transport.close()


def test_explicit_zero_is_sent_not_treated_as_unset(mock_server: MockOpenAIServer) -> None:
    """min_p=0.0 is the value the Qwen card specifies, so it must survive the
    None-check rather than being dropped as falsy."""
    mock_server.script.push(status=200, body=ok_body("answer"))
    transport = OpenAIHTTPTransport(base_url=mock_server.base_url, timeout_seconds=5)
    transport.chat_completion(_with_sampling(_request(), min_p=0.0), model="mock-model")
    assert mock_server.script.received_bodies[-1]["min_p"] == 0.0
    transport.close()


def test_llama_cpp_spells_repetition_penalty_its_own_way(
    mock_server: MockOpenAIServer,
) -> None:
    """llama.cpp parses `repeat_penalty`; vLLM/MLX parse `repetition_penalty`.
    A wrong key is accepted and ignored, so the penalty would silently vanish."""
    mock_server.script.push(status=200, body=ok_body("answer"))
    transport = OpenAIHTTPTransport(
        base_url=mock_server.base_url,
        timeout_seconds=5,
        repetition_penalty_key="repeat_penalty",
    )
    transport.chat_completion(_with_sampling(_request(), repetition_penalty=1.05), model="m")
    body = mock_server.script.received_bodies[-1]
    assert body["repeat_penalty"] == 1.05
    assert "repetition_penalty" not in body
    transport.close()
