from pathlib import Path

import orjson
from typer.testing import CliRunner

from qeval.cli import app

REPO_ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()


def test_performance_run_against_mock_engine(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.chdir(REPO_ROOT)
    output = tmp_path / "perf.json"
    result = runner.invoke(
        app,
        [
            "performance",
            "--experiment",
            str(REPO_ROOT / "configs" / "experiments" / "smoke.yaml"),
            "--prompt-length-words",
            "20",
            "--output-length-tokens",
            "8",
            "--concurrency-levels",
            "1,2",
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    report = orjson.loads(output.read_bytes())
    assert report["latency"]["failed_count"] == 0
    assert [lvl["concurrency"] for lvl in report["concurrency"]["levels"]] == [1, 2]
