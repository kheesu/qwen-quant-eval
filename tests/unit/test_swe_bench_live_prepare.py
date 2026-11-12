"""SWE-bench-Live MultiLang post-release cell: the converter, the
contamination rule and the committed id-lists (journal 2026-10-18).

No network: the converter is exercised on two-line fixture rows, and the
committed subsets/ + prepare_manifest.json are checked against each other
(both are in git; tasks.jsonl / instances.jsonl are not).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from qeval.agents.base import AgentTask, agent_benchmark_id
from qeval.external.swe_live import (
    MULTILANG_BENCHMARK_ID,
    MULTILANG_LANGUAGES,
    RELEASE_DATE,
    id_list_document,
    is_on_release_day,
    is_post_release,
    multilang_image_for,
    multilang_task,
    per_language_counts,
    post_release_ids,
    pre_release_ids_in_month,
    rule_text,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PREPARED = REPO_ROOT / "datasets" / "prepared" / MULTILANG_BENCHMARK_ID


def _row(instance_id: str = "org__Repo-1", created_at: str = "2026-07-10T09:36:44Z") -> dict:
    return {
        "instance_id": instance_id,
        "repo": "org/Repo",
        "base_commit": "abc123",
        "problem_statement": "Something is broken.",
        "created_at": created_at,
        "docker_image": (
            f"starryzhang/sweb.eval.x86_64.{instance_id.replace('__', '_1776_').lower()}"
        ),
        "rebuild_cmds": ["cargo build"],
        "test_cmds": ["cd /testbed ; cargo test"],
        "print_cmds": ["cat out.log"],
        "log_parser": "def parser(log):\n    return {}\n",
        "FAIL_TO_PASS": ["a::b"],
        "PASS_TO_PASS": [],
    }


# --------------------------------------------------------------------------- #
# the rule
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("created_at", "expected"),
    [
        ("2026-07-10T09:36:44Z", True),
        ("2026-04-22T00:00:00Z", True),
        # The literal rule's edge: a timestamp on the release day compares
        # greater than the bare date, so release-day tasks are included.
        ("2026-04-21T10:00:00Z", True),
        ("2026-04-21", False),
        ("2026-04-20T23:59:59Z", False),
        ("2025-06-13 10:18:30", False),
    ],
)
def test_rule_is_the_literal_string_comparison(created_at: str, expected: bool) -> None:
    assert RELEASE_DATE == "2026-04-21"
    assert is_post_release(created_at) is expected


def test_release_day_edge_is_identifiable() -> None:
    assert is_on_release_day("2026-04-21T10:00:00Z")
    assert not is_on_release_day("2026-04-22T00:00:00Z")


def test_malformed_timestamps_are_refused_not_classified() -> None:
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        is_post_release("yesterday")
    with pytest.raises(ValueError):
        is_post_release("")


def test_post_release_and_pre_release_month_partition_the_month() -> None:
    rows = [
        _row("a__a-1", "2026-04-02T00:00:00Z"),
        _row("b__b-2", "2026-04-21T08:00:00Z"),
        _row("c__c-3", "2026-04-30T00:00:00Z"),
        _row("d__d-4", "2026-05-01T00:00:00Z"),
        _row("e__e-5", "2026-03-31T23:00:00Z"),
    ]
    assert post_release_ids(rows) == ["b__b-2", "c__c-3", "d__d-4"]
    assert pre_release_ids_in_month(rows, "2026-04") == ["a__a-1"]
    with pytest.raises(ValueError, match="YYYY-MM"):
        pre_release_ids_in_month(rows, "April")


def test_rule_text_states_the_edge() -> None:
    text = rule_text()
    assert "created_at > '2026-04-21'" in text
    assert "2026-04-21 itself" in text


# --------------------------------------------------------------------------- #
# the converter
# --------------------------------------------------------------------------- #
def test_image_name_follows_the_upstream_derivation() -> None:
    assert (
        multilang_image_for("NVlabs__cuda-oxide-381")
        == "docker.io/starryzhang/sweb.eval.x86_64.nvlabs_1776_cuda-oxide-381:latest"
    )


def test_task_row_is_a_valid_agent_task_with_language_and_date() -> None:
    task = multilang_task(_row(), "rust", "datasets/prepared/x/instances.jsonl")
    model = AgentTask.model_validate(task)
    assert model.id == "org__Repo-1"
    assert model.prompt == "Something is broken."
    assert model.validator_command is None
    assert model.metadata["validator"] == "swe-bench-live"
    assert model.metadata["language"] == "rust"
    assert model.metadata["created_at"] == "2026-07-10T09:36:44Z"
    assert (
        model.metadata["image"] == "docker.io/starryzhang/sweb.eval.x86_64.org_1776_repo-1:latest"
    )
    assert model.metadata["instances_path"] == "datasets/prepared/x/instances.jsonl"
    assert model.validator_timeout_seconds > 1800


def test_task_refuses_a_row_whose_image_column_disagrees() -> None:
    row = _row()
    row["docker_image"] = "starryzhang/sweb.eval.x86_64.somethingelse"
    with pytest.raises(ValueError, match="docker_image"):
        multilang_task(row, "rust", "i.jsonl")


def test_task_refuses_an_unknown_language() -> None:
    with pytest.raises(ValueError, match="language"):
        multilang_task(_row(), "cobol", "i.jsonl")


def test_id_list_document_carries_the_rule_as_provenance() -> None:
    doc = id_list_document(
        benchmark_id="b",
        name="post_release_rust",
        ids=["x", "y"],
        hf_repo="r",
        hf_revision="deadbeef",
        rule=rule_text(),
        written="2026-10-18",
        language="rust",
    )
    assert doc["size"] == 2
    assert doc["provenance"]["release_date"] == RELEASE_DATE
    assert doc["provenance"]["language"] == "rust"
    assert "2026-04-21" in doc["provenance"]["rule"]


def test_per_language_counts() -> None:
    tasks = [
        {"metadata": {"language": "c"}},
        {"metadata": {"language": "rust"}},
        {"metadata": {"language": "c"}},
    ]
    assert per_language_counts(tasks) == {"c": 2, "rust": 1}


# --------------------------------------------------------------------------- #
# the committed subsets (frozen 2026-10-18)
# --------------------------------------------------------------------------- #
def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def test_committed_subsets_partition_post_release_all_by_language() -> None:
    manifest = _load(PREPARED / "prepare_manifest.json")
    all_doc = _load(PREPARED / "subsets" / "post_release_all.json")
    all_ids = all_doc["ids"]
    assert all_ids == sorted(all_ids)
    assert len(set(all_ids)) == len(all_ids) == all_doc["size"]
    assert manifest["post_release_total"] == len(all_ids)

    seen: list[str] = []
    for language in MULTILANG_LANGUAGES:
        path = PREPARED / "subsets" / f"post_release_{language}.json"
        expected = manifest["per_language"][language]["post_release"]
        if expected == 0:
            assert not path.exists(), f"{language} has 0 post-release tasks but an id-list"
            continue
        doc = _load(path)
        assert doc["size"] == len(doc["ids"]) == expected, language
        assert doc["ids"] == sorted(doc["ids"])
        assert doc["provenance"]["language"] == language
        assert doc["provenance"]["hf_revision"] == manifest["hf_revision"]
        assert doc["provenance"]["rule"] == manifest["date_rule"]
        assert doc["benchmark_id"] == MULTILANG_BENCHMARK_ID
        seen += doc["ids"]
    assert sorted(seen) == all_ids, "per-language lists must partition post_release_all"


def test_committed_counts_match_what_was_verified_on_2026_10_18() -> None:
    """The counts the cell was specified against. A re-fetch at a different
    revision would change them — and must then change this test on purpose."""
    manifest = _load(PREPARED / "prepare_manifest.json")
    assert manifest["hf_revision"] == "3638632e8153a10ca422c1022bed79023084b5c9"
    assert manifest["row_count"] == 1077
    assert manifest["post_release_total"] == 334
    assert {k: v["post_release"] for k, v in manifest["per_language"].items()} == {
        "go": 0,
        "js": 15,
        "ts": 0,
        "rust": 77,
        "java": 51,
        "c": 74,
        "cpp": 65,
        "cs": 52,
    }
    assert manifest["release_date"] == RELEASE_DATE
    assert manifest["validator"] == "swe-bench-live"
    assert manifest["validated_on_hardware"] is False
    # Gold validation ran once on 2026-10-19 (journal §5): 47/50 of the C cell pass.
    assert manifest["gold_validated"] is True
    gold = manifest["gold_validation"]["post_release_c50"]
    assert gold["passed_per_run"] == [47]
    assert len(gold["dropped_ids"]) == 3


# --------------------------------------------------------------------------- #
# identity: benchmark id from the prepared dir, experiment configs reused
# --------------------------------------------------------------------------- #
def test_benchmark_id_is_the_prepared_directory() -> None:
    assert agent_benchmark_id(PREPARED / "tasks.jsonl") == "swe-bench-live-multilang"


def test_cell_reuses_the_final_experiment_and_harness_configs_unchanged() -> None:
    """`agent run` records the benchmark id from the task file, so the four
    final_*.yaml rungs drive this cell without variants; the benchmark config
    must say so rather than point at a new experiment file."""
    config = yaml.safe_load(
        (REPO_ROOT / "configs" / "agent_benchmarks" / "swe_bench_live_multilang.yaml").read_text()
    )
    assert config["id"] == MULTILANG_BENCHMARK_ID
    assert config["experiment_config"] == "configs/experiments/final_bf16_llama_cpp.yaml"
    assert config["harness_config"] == "configs/harnesses/mini_swe_agent_swebench.yaml"
    assert config["evaluation"]["validator"] == "swe-bench-live"
    assert (
        config["dataset"]["hf_revision"] == _load(PREPARED / "prepare_manifest.json")["hf_revision"]
    )
    assert not list((REPO_ROOT / "configs" / "experiments").glob("*live*"))
