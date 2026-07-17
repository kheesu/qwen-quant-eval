"""Golden test (spec section 20.3): a committed, completed fixture run under
tests/golden/fixture_run/ that must stay reproducible. Provenance fields
inside the fixture (hostname, GPU details, git commit) were sanitized by hand
after being generated — this test only checks structural/deterministic
properties, never real machine identity.
"""

from pathlib import Path

import pytest

from qeval.config import config_hash, resolve_experiment_config
from qeval.io import read_jsonl

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_RUN = Path(__file__).resolve().parent / "fixture_run"
SMOKE_CONFIG = REPO_ROOT / "configs" / "experiments" / "smoke.yaml"


@pytest.fixture(autouse=True)
def _chdir_repo_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)


def test_fixture_run_exists() -> None:
    assert FIXTURE_RUN.is_dir()
    assert (FIXTURE_RUN / "resolved_config.yaml").exists()


def test_resolving_smoke_today_matches_fixtures_config_hash() -> None:
    """The same experiment config must resolve to the same hash the fixture
    was generated with — this is the whole point of a config hash."""
    resolved = resolve_experiment_config(SMOKE_CONFIG)
    fixture_hash = (FIXTURE_RUN / "config_hash.txt").read_text().strip()
    assert config_hash(resolved) == fixture_hash


def test_fixture_status_is_completed() -> None:
    import orjson

    status = orjson.loads((FIXTURE_RUN / "status.json").read_bytes())
    assert status["state"] == "COMPLETED"


def test_fixture_requests_and_responses_are_expected() -> None:
    requests = read_jsonl(FIXTURE_RUN / "requests.jsonl")
    responses = read_jsonl(FIXTURE_RUN / "responses.jsonl")
    assert len(requests) == 10
    assert len(responses) == 10
    request_ids = {r["request_id"] for r in requests}
    response_ids = {r["request_id"] for r in responses}
    assert response_ids == request_ids


def test_fixture_metrics_reference_known_requests() -> None:
    requests = {r["request_id"] for r in read_jsonl(FIXTURE_RUN / "requests.jsonl")}
    metrics = read_jsonl(FIXTURE_RUN / "metrics.jsonl")
    assert metrics
    for m in metrics:
        assert m["request_id"] in requests


def test_fixture_validates_via_cli_logic() -> None:
    from typer.testing import CliRunner

    from qeval.cli import app

    runner = CliRunner()
    result = runner.invoke(app, ["run", "validate", "--run-dir", str(FIXTURE_RUN)])
    assert result.exit_code == 0, result.output


def test_fixture_summary_reports_all_samples_completed() -> None:
    import orjson

    summary = orjson.loads((FIXTURE_RUN / "summary.json").read_bytes())
    assert summary["samples_requested"] == 10
    assert summary["samples_completed"] == 10
    assert summary["samples_failed"] == 0
