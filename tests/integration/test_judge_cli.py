"""End-to-end `qeval judge run` / `qeval judge calibrate` against a local
mock OpenAI-compatible server (never a real, paid API call)."""

from __future__ import annotations

import json
from pathlib import Path

import orjson
from typer.testing import CliRunner

from qeval.cli import app
from tests.integration.mock_openai_server import MockOpenAIServer

runner = CliRunner()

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


def test_judge_run_cli(tmp_path: Path, monkeypatch, mock_server: MockOpenAIServer) -> None:  # noqa: ANN001
    monkeypatch.setenv("JUDGE_API_KEY", "sk-test")
    judge_config = tmp_path / "judge.yaml"
    judge_config.write_text(
        f"""
provider_id: openai_compatible
api_model: mock-judge-model
api_key_env_var: JUDGE_API_KEY
base_url: {mock_server.base_url}
temperature: 0.0
rubric_version: v1
output_schema_path: src/qeval/judges/schemas.py
"""
    )
    input_path = tmp_path / "requests.jsonl"
    input_path.write_text(
        json.dumps(
            {
                "judge_request_id": "jr-1",
                "problem": "2+2?",
                "candidate_trace": "2+2=4",
                "candidate_final_answer": "4",
                "rubric_version": "v1",
                "output_json_schema": {},
                "provider_id": "openai_compatible",
                "api_model": "mock-judge-model",
                "content_hash": "abc",
            }
        )
        + "\n"
    )
    output_path = tmp_path / "responses.jsonl"

    mock_server.script.push(
        status=200,
        body={
            "model": "mock-judge-model",
            "choices": [{"message": {"content": json.dumps(VALID_VERDICT)}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 5},
        },
    )
    result = runner.invoke(
        app,
        [
            "judge",
            "run",
            "--judge",
            str(judge_config),
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ],
    )
    assert result.exit_code == 0, result.output
    responses = [orjson.loads(line) for line in output_path.read_bytes().splitlines()]
    assert len(responses) == 1
    assert responses[0]["parsing_status"] == "ok"


def test_judge_calibrate_cli(tmp_path: Path) -> None:
    labels_path = tmp_path / "labels.jsonl"
    labels_path.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {
                    "example_id": "1",
                    "actual_trace_valid": True,
                    "predicted_trace_valid": True,
                },
                {
                    "example_id": "2",
                    "actual_trace_valid": False,
                    "predicted_trace_valid": False,
                    "actual_first_error_step": 3,
                    "predicted_first_error_step": 3,
                },
            ]
        )
    )
    result = runner.invoke(app, ["judge", "calibrate", "--labels", str(labels_path)])
    assert result.exit_code == 0, result.output
    assert "trace_validity_accuracy" in result.output
