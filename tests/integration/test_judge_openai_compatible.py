"""Mocked judge integration test (spec section 20/26 Phase 6) — never makes a
real, paid API request. Uses the same local mock server as the engine
transport tests.
"""

from __future__ import annotations

import json

import pytest

from qeval.judges.openai_compatible import MissingJudgeAPIKeyError, OpenAICompatibleJudge
from qeval.judges.schemas import REQUIRED_JUDGE_OUTPUT_SCHEMA, JudgeRequest
from tests.integration.mock_openai_server import MockOpenAIServer

VALID_VERDICT = {
    "trace_valid": True,
    "first_error_step": None,
    "error_type": None,
    "severity": "none",
    "later_recovery": False,
    "answer_supported_by_trace": True,
    "looping": False,
    "confidence": 0.9,
}


def _judge_request() -> JudgeRequest:
    return JudgeRequest(
        judge_request_id="jr-1",
        problem="What is 2+2?",
        candidate_trace="2+2=4",
        candidate_final_answer="4",
        reference_answer="4",
        rubric_version="v1",
        output_json_schema=REQUIRED_JUDGE_OUTPUT_SCHEMA,
        provider_id="openai_compatible",
        api_model="mock-judge-model",
        content_hash="abc",
    )


def test_missing_api_key_raises(
    monkeypatch: pytest.MonkeyPatch, mock_server: MockOpenAIServer
) -> None:
    monkeypatch.delenv("JUDGE_API_KEY", raising=False)
    with pytest.raises(MissingJudgeAPIKeyError):
        OpenAICompatibleJudge(base_url=mock_server.base_url, api_key_env_var="JUDGE_API_KEY")


def test_never_logs_api_key_value(
    monkeypatch: pytest.MonkeyPatch,
    mock_server: MockOpenAIServer,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("JUDGE_API_KEY", "sk-should-never-appear-in-output")
    judge = OpenAICompatibleJudge(base_url=mock_server.base_url, api_key_env_var="JUDGE_API_KEY")
    mock_server.script.push(
        status=200,
        body={
            "model": "mock-judge-model",
            "choices": [{"message": {"content": json.dumps(VALID_VERDICT)}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        },
    )
    judge.judge([_judge_request()])
    captured = capsys.readouterr()
    assert "sk-should-never-appear-in-output" not in captured.out
    assert "sk-should-never-appear-in-output" not in captured.err
    judge.close()


def test_valid_verdict_is_parsed(
    monkeypatch: pytest.MonkeyPatch, mock_server: MockOpenAIServer
) -> None:
    monkeypatch.setenv("JUDGE_API_KEY", "sk-test")
    judge = OpenAICompatibleJudge(base_url=mock_server.base_url, api_key_env_var="JUDGE_API_KEY")
    mock_server.script.push(
        status=200,
        body={
            "model": "mock-judge-model",
            "choices": [{"message": {"content": json.dumps(VALID_VERDICT)}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        },
    )
    responses = judge.judge([_judge_request()])
    assert responses[0].parsing_status == "ok"
    assert responses[0].parsed is not None
    assert responses[0].parsed.confidence == 0.9
    judge.close()


def test_malformed_json_content_is_recorded_not_raised(
    monkeypatch: pytest.MonkeyPatch, mock_server: MockOpenAIServer
) -> None:
    monkeypatch.setenv("JUDGE_API_KEY", "sk-test")
    judge = OpenAICompatibleJudge(base_url=mock_server.base_url, api_key_env_var="JUDGE_API_KEY")
    mock_server.script.push(
        status=200,
        body={
            "model": "mock-judge-model",
            "choices": [{"message": {"content": "not valid json"}}],
            "usage": {},
        },
    )
    responses = judge.judge([_judge_request()])
    assert responses[0].parsing_status == "malformed"
    assert responses[0].parsed is None
    judge.close()


def test_refusal_shape_is_recorded_not_raised(
    monkeypatch: pytest.MonkeyPatch, mock_server: MockOpenAIServer
) -> None:
    monkeypatch.setenv("JUDGE_API_KEY", "sk-test")
    judge = OpenAICompatibleJudge(base_url=mock_server.base_url, api_key_env_var="JUDGE_API_KEY")
    mock_server.script.push(status=200, body={"model": "mock-judge-model", "choices": []})
    responses = judge.judge([_judge_request()])
    assert responses[0].parsing_status == "refused"
    judge.close()
