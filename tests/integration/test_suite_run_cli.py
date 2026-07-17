"""End-to-end `qeval suite plan` / `run` / `resume` against the mock engine."""

from __future__ import annotations

from pathlib import Path

import orjson
from typer.testing import CliRunner

from qeval.cli import app
from qeval.io import read_jsonl

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITE_CONFIG = REPO_ROOT / "configs" / "benchmark_suites" / "example_suite.yaml"
SMOKE_EXPERIMENT = REPO_ROOT / "configs" / "experiments" / "smoke.yaml"

runner = CliRunner()


def test_suite_plan_cli_succeeds(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.chdir(REPO_ROOT)
    result = runner.invoke(
        app,
        [
            "suite",
            "plan",
            "--suite",
            str(SUITE_CONFIG),
            "--experiment",
            str(SMOKE_EXPERIMENT),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "plan_hash" in result.output


def test_suite_run_then_resume_is_idempotent(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    run_root = tmp_path / "runs"
    run_root.mkdir()
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("QEVAL_RUN_ROOT", str(run_root))
    manifest_path = tmp_path / "suite_manifest.json"

    result = runner.invoke(
        app,
        [
            "suite",
            "run",
            "--suite",
            str(SUITE_CONFIG),
            "--experiment",
            str(SMOKE_EXPERIMENT),
            "--suite-manifest",
            str(manifest_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert manifest_path.exists()

    manifest = orjson.loads(manifest_path.read_bytes())
    assert manifest["benchmarks"]["smoke-exact-match"]["state"] == "COMPLETED"
    run_id = manifest["benchmarks"]["smoke-exact-match"]["run_id"]
    run_dir = run_root / run_id
    assert run_dir.exists()
    assert len(read_jsonl(run_dir / "responses.jsonl")) == 3  # subset max_samples

    # Resuming a fully-completed suite must be a no-op: no new run directory.
    existing_runs = set(run_root.iterdir())
    result = runner.invoke(app, ["suite", "resume", "--suite-manifest", str(manifest_path)])
    assert result.exit_code == 0, result.output
    assert set(run_root.iterdir()) == existing_runs
