from pathlib import Path

import orjson

from qeval.exports.long_format import build_long_format_rows, write_long_format
from qeval.exports.paired import build_paired_table
from qeval.exports.trajectories import gather_trajectories, write_trajectories_jsonl

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_RUN = REPO_ROOT / "tests" / "golden" / "fixture_run"


def test_build_long_format_rows_from_golden_run() -> None:
    rows = build_long_format_rows([GOLDEN_RUN])
    assert rows
    assert all("condition_id" in r and "pairing_id" in r for r in rows)
    assert all(r["run_dir"] == str(GOLDEN_RUN) for r in rows)


def test_build_long_format_rows_skips_run_without_resolved_config(tmp_path: Path) -> None:
    empty_run = tmp_path / "not-a-run"
    empty_run.mkdir()
    assert build_long_format_rows([empty_run]) == []


def test_write_long_format_jsonl(tmp_path: Path) -> None:
    rows = build_long_format_rows([GOLDEN_RUN])
    output = tmp_path / "out.jsonl"
    write_long_format(rows, output)
    lines = output.read_bytes().splitlines()
    assert len(lines) == len(rows)
    assert orjson.loads(lines[0])["run_id"]


def test_paired_table_pairs_two_conditions() -> None:
    rows = [
        {
            "pairing_id": "p1",
            "metric": "exact_match",
            "value": 1.0,
            "weight_quant": "bf16",
            "run_id": "run-a",
        },
        {
            "pairing_id": "p1",
            "metric": "exact_match",
            "value": 0.0,
            "weight_quant": "q4",
            "run_id": "run-b",
        },
    ]
    paired = build_paired_table(
        rows, reference_condition_value="bf16", comparison_dimension="weight_quant"
    )
    assert len(paired) == 1
    assert paired[0]["delta"] == -1.0
    assert paired[0]["reference_run_id"] == "run-a"
    assert paired[0]["comparison_run_id"] == "run-b"


def test_paired_table_skips_rows_missing_reference() -> None:
    rows = [
        {"pairing_id": "p1", "metric": "m", "value": 1.0, "weight_quant": "q4", "run_id": "run-b"},
    ]
    paired = build_paired_table(
        rows, reference_condition_value="bf16", comparison_dimension="weight_quant"
    )
    assert paired == []


def test_gather_trajectories_empty_without_agent_runs(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    assert gather_trajectories([run_dir]) == []


def test_write_trajectories_jsonl_roundtrip(tmp_path: Path) -> None:
    records = [{"run_dir": "x", "result": {"a": 1}, "trajectory": None}]
    output = tmp_path / "traj.jsonl"
    write_trajectories_jsonl(records, output)
    lines = output.read_bytes().splitlines()
    assert len(lines) == 1
    assert orjson.loads(lines[0])["result"]["a"] == 1
