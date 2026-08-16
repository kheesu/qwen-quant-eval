"""End-to-end checks that repetitions produce independent draws.

Two separate breakages are covered, because they hid each other: the run loop
issued every repetition with the same seed, and `suite run` dropped the suite's
repetition count entirely while the planner kept counting it into
`estimated_requests`.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from typer.testing import CliRunner

from qeval.cli import app
from qeval.exports.long_format import build_long_format_rows
from qeval.io import read_jsonl

REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE_EXPERIMENT = REPO_ROOT / "configs" / "experiments" / "smoke.yaml"
EXAMPLE_SUITE = REPO_ROOT / "configs" / "benchmark_suites" / "example_suite.yaml"

runner = CliRunner()


def test_each_repetition_is_drawn_with_its_own_seed(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    run_root = tmp_path / "runs"
    run_root.mkdir()
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("QEVAL_RUN_ROOT", str(run_root))

    result = runner.invoke(
        app,
        ["run", "--config", str(SMOKE_EXPERIMENT), "--set", "repetitions.count=3"],
    )
    assert result.exit_code == 0, result.output

    run_dir = next(iter(run_root.iterdir()))
    requests = read_jsonl(run_dir / "requests.jsonl")
    by_repetition: dict[int, set[int]] = {}
    for request in requests:
        by_repetition.setdefault(request["repetition_index"], set()).add(request["seed"])

    assert sorted(by_repetition) == [0, 1, 2]
    # One seed per repetition, and a different one for each.
    seeds = [next(iter(by_repetition[k])) for k in sorted(by_repetition)]
    assert all(len(by_repetition[k]) == 1 for k in by_repetition)
    assert len(set(seeds)) == 3, f"repetitions must be independent draws, got seeds {seeds}"

    base_seed = yaml.safe_load((run_dir / "resolved_config.yaml").read_text())["generation"]["seed"]
    assert seeds[0] == base_seed, "repetition 0 must keep the configured seed"
    assert seeds == [base_seed, base_seed + 1, base_seed + 2]

    # The request's own generation snapshot must agree with the seed it was
    # sent with, or provenance disagrees with itself.
    for request in requests:
        assert request["generation"]["seed"] == request["seed"]


def test_single_repetition_is_unchanged(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """The 115 runs on disk were all count=1; that condition must not move."""
    run_root = tmp_path / "runs"
    run_root.mkdir()
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("QEVAL_RUN_ROOT", str(run_root))

    result = runner.invoke(app, ["run", "--config", str(SMOKE_EXPERIMENT)])
    assert result.exit_code == 0, result.output

    run_dir = next(iter(run_root.iterdir()))
    config = yaml.safe_load((run_dir / "resolved_config.yaml").read_text())
    for request in read_jsonl(run_dir / "requests.jsonl"):
        assert request["seed"] == config["generation"]["seed"]


def test_suite_repetitions_reach_the_run(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """The planner counted execution.repetitions into estimated_requests while
    the runner dropped it, so a suite asking for 2 repeats ran 1 and the plan's
    own estimate was twice the truth."""
    run_root = tmp_path / "runs"
    run_root.mkdir()
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("QEVAL_RUN_ROOT", str(run_root))

    suite_path = tmp_path / "repeated_suite.yaml"
    suite = yaml.safe_load(EXAMPLE_SUITE.read_text())
    suite["execution"]["repetitions"] = 2
    suite_path.write_text(yaml.safe_dump(suite))

    result = runner.invoke(
        app,
        ["suite", "run", "--suite", str(suite_path), "--experiment", str(SMOKE_EXPERIMENT)],
    )
    assert result.exit_code == 0, result.output

    run_dir = next(iter(run_root.iterdir()))
    config = yaml.safe_load((run_dir / "resolved_config.yaml").read_text())
    assert config["repetitions"]["count"] == 2

    repetitions = {r["repetition_index"] for r in read_jsonl(run_dir / "requests.jsonl")}
    assert repetitions == {0, 1}


def test_long_format_reports_the_per_draw_seed(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """`analyze variance` buckets by sampling_seed. Reading it from the config
    would put every repetition in one bucket and report no variance at all —
    while condition_id must still treat the repetitions as one condition."""
    run_root = tmp_path / "runs"
    run_root.mkdir()
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("QEVAL_RUN_ROOT", str(run_root))

    assert (
        runner.invoke(
            app, ["run", "--config", str(SMOKE_EXPERIMENT), "--set", "repetitions.count=2"]
        ).exit_code
        == 0
    )
    run_dir = next(iter(run_root.iterdir()))
    rows = build_long_format_rows([run_dir])
    assert rows

    seeds_by_repetition = {row["repetition"]: row["sampling_seed"] for row in rows}
    assert len(set(seeds_by_repetition.values())) == 2, "each repetition is its own seed bucket"
    # ...but one condition, not two.
    assert len({row["condition_id"] for row in rows}) == 1
