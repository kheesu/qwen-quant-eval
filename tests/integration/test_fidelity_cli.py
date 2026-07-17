"""CLI tests for `qeval divergence teacher-forced` and `qeval fidelity`."""

from __future__ import annotations

from pathlib import Path

import yaml
from typer.testing import CliRunner

from qeval.cli import app
from tests.integration.mock_openai_server import MockOpenAIServer

runner = CliRunner()


def _vllm_engine_config(tmp_path: Path, base_url: str) -> Path:
    # vLLM adapter uses the endpoint verbatim (it already includes /v1), and the
    # provider posts to {endpoint}/completions + /tokenize — point it at the mock.
    cfg = {
        "manifest_id": "mock-vllm",
        "engine_kind": "vllm",
        "endpoint": base_url,
        "api_model": "m",
        "engine_version_pin": "vllm==test",
    }
    p = tmp_path / "engine.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_teacher_forced_trace_and_compare(tmp_path: Path, mock_server: MockOpenAIServer) -> None:
    mock_server.script.post_routes["/tokenize"] = {"tokens": [10, 20, 30]}
    mock_server.script.post_routes["/completions"] = {
        "choices": [
            {
                "prompt_logprobs": [
                    None,
                    {"20": {"logprob": -0.1, "rank": 1}, "99": {"logprob": -2.0, "rank": 2}},
                    {"30": {"logprob": -0.5, "rank": 1}, "88": {"logprob": -1.0, "rank": 2}},
                ]
            }
        ]
    }
    # /version so vLLM inspect() succeeds.
    mock_server.script.get_routes["/version"] = {"version": "test"}
    engine_cfg = _vllm_engine_config(tmp_path, mock_server.base_url)
    text_file = tmp_path / "text.txt"
    text_file.write_text("hello world")

    trace_out = tmp_path / "trace.yaml"
    result = runner.invoke(
        app,
        [
            "divergence",
            "teacher-forced",
            "trace",
            "--engine-config",
            str(engine_cfg),
            "--text-file",
            str(text_file),
            "--positions",
            "1,2",
            "--top-k",
            "2",
            "--output",
            str(trace_out),
        ],
    )
    assert result.exit_code == 0, result.output
    artifact = yaml.safe_load(trace_out.read_text())
    assert artifact["validated_on_hardware"] is False
    assert artifact["trace"]["reference_token_logprob"] == [-0.1, -0.5]

    # compare the trace against itself -> perfect agreement.
    cmp_out = tmp_path / "cmp.yaml"
    result2 = runner.invoke(
        app,
        [
            "divergence",
            "teacher-forced",
            "compare",
            "--candidate",
            str(trace_out),
            "--reference",
            str(trace_out),
            "--output",
            str(cmp_out),
        ],
    )
    assert result2.exit_code == 0, result2.output
    cmp = yaml.safe_load(cmp_out.read_text())
    assert cmp["top1_agreement"] == [True, True]


def test_fidelity_perplexity_missing_engine_config_exits() -> None:
    result = runner.invoke(app, ["fidelity", "perplexity", "--corpus", "x", "--output", "y"])
    assert result.exit_code != 0


def test_teacher_forced_trace_refuses_engine_without_logprobs(
    tmp_path: Path, mock_server: MockOpenAIServer
) -> None:
    # A mock engine_kind does not declare log_probabilities -> refuse.
    cfg = {"manifest_id": "m", "engine_kind": "mock", "endpoint": mock_server.base_url}
    engine_cfg = tmp_path / "engine.yaml"
    engine_cfg.write_text(yaml.safe_dump(cfg))
    text_file = tmp_path / "t.txt"
    text_file.write_text("hi")
    result = runner.invoke(
        app,
        [
            "divergence",
            "teacher-forced",
            "trace",
            "--engine-config",
            str(engine_cfg),
            "--text-file",
            str(text_file),
            "--output",
            str(tmp_path / "o.yaml"),
        ],
    )
    assert result.exit_code != 0
    assert "log_probabilities" in result.output
