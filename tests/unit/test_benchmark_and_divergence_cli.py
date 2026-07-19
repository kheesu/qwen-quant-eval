from pathlib import Path

from typer.testing import CliRunner

from qeval.cli import app

REPO_ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()


def test_benchmark_verify_succeeds_on_real_dataset(monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.chdir(REPO_ROOT)
    result = runner.invoke(
        app, ["benchmark", "verify", "--config", "configs/benchmarks/custom_structured.yaml"]
    )
    assert result.exit_code == 0, result.output


def test_benchmark_verify_fails_closed_on_unprepared_external(monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.chdir(REPO_ROOT)
    # BFCL v4 still has no converter and no prepared dataset, so verify must
    # fail closed. (RULER now has a repository-owned generator; MMLU-Pro,
    # LongBench v2, JSONSchemaBench, etc. now have converters and may have a
    # locally-prepared, gitignored dataset present.)
    result = runner.invoke(
        app, ["benchmark", "verify", "--config", "configs/benchmarks/bfcl_v4.yaml"]
    )
    assert result.exit_code != 0


def test_benchmark_smoke_renders_without_calling_an_engine(monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.chdir(REPO_ROOT)
    result = runner.invoke(
        app,
        [
            "benchmark",
            "smoke",
            "--config",
            "configs/benchmarks/custom_multiple_choice.yaml",
            "--max-samples",
            "1",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "A)" in result.output


def test_benchmark_prepare_is_a_noop_for_repository_owned_benchmark(monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.chdir(REPO_ROOT)
    result = runner.invoke(
        app, ["benchmark", "prepare", "--config", "configs/benchmarks/custom_structured.yaml"]
    )
    assert result.exit_code == 0, result.output
    assert "nothing to prepare" in result.output


def test_divergence_free_running_identical_texts() -> None:
    result = runner.invoke(
        app, ["divergence", "free-running", "--text-a", "hello", "--text-b", "hello"]
    )
    assert result.exit_code == 0, result.output
    assert "'final_answer_agreement': True" in result.output


def test_divergence_free_running_reports_first_divergence() -> None:
    result = runner.invoke(
        app, ["divergence", "free-running", "--text-a", "a b c", "--text-b", "a b d"]
    )
    assert result.exit_code == 0, result.output
    assert "'first_divergent_token_index': 2" in result.output


def test_divergence_teacher_forced_is_now_a_subgroup() -> None:
    # Bare `teacher-forced` with no subcommand is a usage error (it now has
    # trace/compare subcommands); it is no longer a not-implemented stub.
    result = runner.invoke(app, ["divergence", "teacher-forced"])
    assert result.exit_code != 0
    result_trace_help = runner.invoke(app, ["divergence", "teacher-forced", "trace", "--help"])
    assert result_trace_help.exit_code == 0
    assert "--engine-config" in result_trace_help.output


def test_teacher_forced_trace_requires_engine_config() -> None:
    # No default engine — the required --engine-config must be enforced.
    result = runner.invoke(app, ["divergence", "teacher-forced", "trace"])
    assert result.exit_code != 0
