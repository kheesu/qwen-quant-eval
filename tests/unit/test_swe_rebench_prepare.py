"""SWE-rebench leaderboard post-release cell: converter and committed
id-lists (journal 2026-10-18). No network."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from qeval.agents.base import AgentTask, agent_benchmark_id
from qeval.external.swe_live import (
    REBENCH_BENCHMARK_ID,
    RELEASE_DATE,
    post_release_ids,
    pre_release_ids_in_month,
    rebench_image_for,
    rebench_task,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PREPARED = REPO_ROOT / "datasets" / "prepared" / REBENCH_BENCHMARK_ID


def _row(instance_id: str = "org__repo-10", created_at: str = "2026-05-02 11:45:06") -> dict:
    image = f"swerebench/sweb.eval.x86_64.{instance_id.replace('__', '_1776_')}:latest"
    return {
        "instance_id": instance_id,
        "repo": "org/repo",
        "base_commit": "abc123",
        "problem_statement": "Bug report text.",
        "created_at": created_at,
        "version": "unknown",
        "docker_image": image,
        "image_name": image,
        "install_config": {"test_cmd": "pytest -rA", "log_parser": "parse_log_pytest"},
        "FAIL_TO_PASS": ["tests/test_a.py::test_a"],
        "PASS_TO_PASS": [],
    }


def test_task_row_is_a_valid_agent_task() -> None:
    task = AgentTask.model_validate(rebench_task(_row(), "datasets/prepared/x/instances.jsonl"))
    assert task.id == "org__repo-10"
    assert task.validator_command is None
    assert task.metadata["validator"] == "swe-rebench"
    assert task.metadata["language"] == "python"
    assert task.metadata["image"] == "docker.io/swerebench/sweb.eval.x86_64.org_1776_repo-10:latest"
    assert task.metadata["created_at"] == "2026-05-02 11:45:06"
    assert task.validator_timeout_seconds == 1800.0


def test_image_comes_from_the_row_and_must_be_in_the_swerebench_namespace() -> None:
    assert rebench_image_for(_row()).startswith("docker.io/swerebench/sweb.eval.x86_64.")
    bad = _row()
    bad["docker_image"] = bad["image_name"] = "someone/else:latest"
    with pytest.raises(ValueError, match="swerebench"):
        rebench_image_for(bad)


def test_image_columns_must_agree() -> None:
    row = _row()
    row["image_name"] = "swerebench/sweb.eval.x86_64.other:latest"
    with pytest.raises(ValueError, match="image_name"):
        rebench_image_for(row)


def test_row_without_a_test_command_cannot_become_a_task() -> None:
    """The fork indexes install_config['test_cmd'] unconditionally; such a
    row would score as an infrastructure error, never as a model result."""
    row = _row()
    row["install_config"] = {"log_parser": "parse_log_pytest"}
    with pytest.raises(ValueError, match="test_cmd"):
        rebench_task(row, "i.jsonl")


def test_clean_and_april_pre_release_lists_never_overlap() -> None:
    rows = [
        _row("a__a-1", "2026-04-03 00:00:00"),
        _row("b__b-2", "2026-04-21 09:00:00"),
        _row("c__c-3", "2026-04-28 00:00:00"),
        _row("d__d-4", "2026-05-12 11:45:06"),
    ]
    clean = post_release_ids(rows)
    april = pre_release_ids_in_month(rows, "2026-04")
    assert clean == ["b__b-2", "c__c-3", "d__d-4"]
    assert april == ["a__a-1"]
    assert not set(clean) & set(april)


# --------------------------------------------------------------------------- #
# committed subsets (frozen 2026-10-18)
# --------------------------------------------------------------------------- #
def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def test_committed_lists_are_disjoint_and_labelled() -> None:
    manifest = _load(PREPARED / "prepare_manifest.json")
    clean = _load(PREPARED / "subsets" / "post_release.json")
    april = _load(PREPARED / "subsets" / "post_cutoff_pre_release_2026-04.json")
    assert clean["ids"] == sorted(clean["ids"]) and clean["size"] == len(clean["ids"])
    assert april["ids"] == sorted(april["ids"]) and april["size"] == len(april["ids"])
    assert not set(clean["ids"]) & set(april["ids"])
    assert clean["size"] == manifest["post_release_total"]
    assert april["size"] == manifest["pre_release_2026_04_total"]
    assert april["provenance"]["clean"] is False
    assert "PRE-RELEASE" in april["provenance"]["rule"]
    assert "clean" not in clean["provenance"] or clean["provenance"]["clean"] is not False
    assert clean["provenance"]["rule"] == manifest["date_rule"]
    assert clean["provenance"]["hf_revision"] == manifest["hf_revision"]


def test_committed_counts_match_what_was_verified_on_2026_10_18() -> None:
    manifest = _load(PREPARED / "prepare_manifest.json")
    assert manifest["hf_revision"] == "34d5a58864acf91613740a09ec5d205228dcfa39"
    assert manifest["row_count"] == 860
    assert manifest["post_release_total"] == 34
    assert manifest["pre_release_2026_04_total"] == 30
    assert manifest["created_at_range"][1].startswith("2026-05-12")
    assert manifest["release_date"] == RELEASE_DATE
    assert manifest["validator"] == "swe-rebench"
    assert manifest["validated_on_hardware"] is False
    assert manifest["gold_validated"] is False


def test_benchmark_id_is_the_prepared_directory() -> None:
    assert agent_benchmark_id(PREPARED / "tasks.jsonl") == "swe-rebench-python"


def test_cell_reuses_the_final_experiment_and_harness_configs_unchanged() -> None:
    config = yaml.safe_load(
        (REPO_ROOT / "configs" / "agent_benchmarks" / "swe_rebench_python.yaml").read_text()
    )
    assert config["id"] == REBENCH_BENCHMARK_ID
    assert config["experiment_config"] == "configs/experiments/final_bf16_llama_cpp.yaml"
    assert config["harness_config"] == "configs/harnesses/mini_swe_agent_swebench.yaml"
    assert config["evaluation"]["validator"] == "swe-rebench"
    assert not list((REPO_ROOT / "configs" / "experiments").glob("*rebench*"))
