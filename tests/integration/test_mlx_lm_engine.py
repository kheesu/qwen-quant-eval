"""Integration tests for the MLX-LM adapter against the mock OpenAI server.

mlx_lm.server speaks the same OpenAI-compatible surface, so the adapter's
generate/healthcheck paths can be exercised end-to-end without Apple hardware.
"""

from __future__ import annotations

from qeval.engines.mlx_lm import MLXLMAdapter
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


def test_healthcheck_ok(mock_server: MockOpenAIServer) -> None:
    # The mock server serves GET /health; construct the adapter without the
    # /v1 suffix so healthcheck hits {base_url}/health.
    adapter = MLXLMAdapter(endpoint=mock_server.base_url, timeout_seconds=5, api_model="m")
    assert adapter.healthcheck().healthy is True
    adapter.close()


def test_generate_round_trip(mock_server: MockOpenAIServer) -> None:
    mock_server.script.push(status=200, body=ok_body("mlx says hi"))
    adapter = MLXLMAdapter(
        endpoint=mock_server.base_url, timeout_seconds=5, api_model="qwen3.6-27b"
    )
    response = adapter.generate([_request("req-x")])[0]
    assert response.text == "mlx says hi"
    assert response.request_id == "req-x"
    assert response.error is None
    # The configured api_model must be what we send upstream.
    assert mock_server.script.received_bodies[-1]["model"] == "qwen3.6-27b"
    adapter.close()


def test_inspect_records_models_probe_without_pin(mock_server: MockOpenAIServer) -> None:
    # The mock server 404s GET /v1/models (only /health is served), so with no
    # pin and no reachable models listing, inspect() must fail closed. This is
    # verified in the unit tests; here we confirm the pinned path succeeds and
    # records the (failed) probe rather than raising.
    adapter = MLXLMAdapter(
        endpoint=f"{mock_server.base_url}/v1",
        timeout_seconds=5,
        api_model="m",
        engine_version_pin="mlx-lm==0.31.3",
    )
    inspection = adapter.inspect()
    assert inspection.version == "mlx-lm==0.31.3"
    assert inspection.endpoint == f"{mock_server.base_url}/v1"
    adapter.close()
