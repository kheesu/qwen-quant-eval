from pathlib import Path

import orjson
from typer.testing import CliRunner

from qeval.cli import app

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_RUN = REPO_ROOT / "tests" / "golden" / "fixture_run"
runner = CliRunner()


def test_export_long_format_jsonl(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.chdir(REPO_ROOT)
    output = tmp_path / "out.jsonl"
    result = runner.invoke(
        app,
        [
            "export",
            "long-format",
            "--runs",
            "tests/golden/fixture_run",
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output.exists()
    assert output.read_bytes().splitlines()


def test_export_long_format_parquet(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.chdir(REPO_ROOT)
    output = tmp_path / "out.parquet"
    result = runner.invoke(
        app,
        ["export", "long-format", "--runs", "tests/golden/fixture_run", "--output", str(output)],
    )
    assert result.exit_code == 0, result.output
    assert output.exists()
    import polars as pl

    df = pl.read_parquet(output)
    assert df.height > 0


def test_export_no_matching_runs_fails_closed(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.chdir(REPO_ROOT)
    result = runner.invoke(
        app,
        [
            "export",
            "long-format",
            "--runs",
            "runs/definitely-does-not-exist-*",
            "--output",
            str(tmp_path / "out.jsonl"),
        ],
    )
    assert result.exit_code != 0


def test_export_paired_cli(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.chdir(REPO_ROOT)
    output = tmp_path / "paired.json"
    result = runner.invoke(
        app,
        [
            "export",
            "paired",
            "--runs",
            "tests/golden/fixture_run",
            "--reference-condition-value",
            "bf16",
            "--comparison-dimension",
            "weight_quant",
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    # No second condition exists in this single fixture run, so the paired
    # table is legitimately empty — the point is the command runs cleanly.
    assert orjson.loads(output.read_bytes()) == []
