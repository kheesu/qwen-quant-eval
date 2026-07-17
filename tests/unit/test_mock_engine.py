from qeval.engines.mock import MockEngineAdapter
from qeval.schemas import ChatMessage, GenerationRequest, GenerationSection


def _request(example_id: str) -> GenerationRequest:
    return GenerationRequest(
        run_id="r",
        request_id="req-1",
        example_id=example_id,
        repetition_index=0,
        seed=1,
        messages=[ChatMessage(role="user", content="hi")],
        generation=GenerationSection(seed=1, max_output_tokens=10, context_length=100),
        submitted_at="2026-01-01T00:00:00.000Z",
        content_hash="abc",
    )


def test_mock_returns_canned_response() -> None:
    adapter = MockEngineAdapter(responses={"ex1": "canned"})
    response = adapter.generate([_request("ex1")])[0]
    assert response.text == "canned"
    assert response.error is None
    assert response.content_hash


def test_mock_falls_back_to_echo() -> None:
    adapter = MockEngineAdapter()
    response = adapter.generate([_request("unknown-example")])[0]
    assert "hi" in response.text


def test_mock_never_calls_network() -> None:
    # No assertion needed beyond "this doesn't hang or raise" — MockEngineAdapter
    # must not perform any I/O. Healthcheck must be instant and always healthy.
    adapter = MockEngineAdapter()
    assert adapter.healthcheck().healthy is True
    assert adapter.capabilities().chat_completion is True
