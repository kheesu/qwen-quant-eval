"""Converters and subset rules for the two post-release agent cells
(prepared 2026-10-18, not launched):

- **SWE-bench-Live MultiLang** (``SWE-bench-Live/MultiLang``, eight language
  splits) → benchmark id ``swe-bench-live-multilang``, scored by the
  microsoft/SWE-bench-Live evaluation script (validator kind ``swe-bench-live``).
- **SWE-rebench leaderboard** (``nebius/SWE-rebench-leaderboard``, split
  ``test``) → benchmark id ``swe-rebench-python``, scored by Nebius's
  SWE-bench fork, which sources per-task install/test commands from
  ``install_config`` (validator kind ``swe-rebench``).

Everything here is pure: it maps upstream rows to ``AgentTask`` rows and
applies the contamination rule, so it is unit-testable from two-line fixtures.
Network, docker and file layout live in ``scripts/prepare_swe_bench_live.py``
and ``scripts/prepare_swe_rebench.py``.

The contamination rule (the user's requirement, applied literally): a task is
*post-release* when ``created_at > '2026-04-21'`` — a string comparison on the
upstream timestamp against Qwen3.6-27B's release date. Note the edge this
implies: a timestamp on the release day itself (``2026-04-21T10:00:00Z``)
compares greater than the bare date and is therefore INCLUDED. That is what
the rule as written selects and what the frozen counts (334 MultiLang / 34
SWE-rebench, verified 2026-10-18) contain; the handful of release-day ids are
listed in each manifest so a reviewer can drop them. Recorded as provenance
in every id-list and in the prepared directory's manifest.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

# Qwen3.6-27B public release date (model card / HF repo creation). The rule is
# `created_at > RELEASE_DATE` on the calendar day.
RELEASE_DATE = "2026-04-21"

MULTILANG_HF_REPO = "SWE-bench-Live/MultiLang"
MULTILANG_LANGUAGES = ("go", "js", "ts", "rust", "java", "c", "cpp", "cs")
MULTILANG_BENCHMARK_ID = "swe-bench-live-multilang"
MULTILANG_VALIDATOR = "swe-bench-live"
MULTILANG_IMAGE_NAMESPACE = "starryzhang"

REBENCH_HF_REPO = "nebius/SWE-rebench-leaderboard"
REBENCH_HF_SPLIT = "test"
REBENCH_BENCHMARK_ID = "swe-rebench-python"
REBENCH_VALIDATOR = "swe-rebench"
REBENCH_IMAGE_NAMESPACE = "swerebench"

# Per-task scoring ceilings. Verified uses 1800 s (the official harness's own
# default). MultiLang instances rebuild compiled projects (cargo/maven/cmake)
# before running the tests and the upstream script allows 150 min per command,
# so a tighter outer bound would score slow-but-correct patches as timeouts.
MULTILANG_VALIDATOR_TIMEOUT_SECONDS = 5400.0
REBENCH_VALIDATOR_TIMEOUT_SECONDS = 1800.0

_DAY = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")


def created_day(created_at: Any) -> str:
    """``YYYY-MM-DD`` of an upstream ``created_at`` value.

    MultiLang stores ``2026-07-10T09:36:44Z``; SWE-rebench stores
    ``2025-06-13 10:18:30``. Both start with the day, which is all the rule
    needs. Anything else is a malformed row and is refused rather than
    silently classified.
    """
    text = str(created_at).strip()
    match = _DAY.match(text)
    if match is None:
        raise ValueError(f"created_at {created_at!r} does not start with YYYY-MM-DD")
    return text[:10]


def is_post_release(created_at: Any, release_date: str = RELEASE_DATE) -> bool:
    """``created_at > release_date`` exactly as the requirement states it: a
    plain string comparison of the upstream timestamp against the date. Both
    upstream formats sort lexicographically as time, so this is a time
    comparison with the release-day edge described in the module docstring.
    Malformed timestamps are refused rather than silently classified."""
    created_day(created_at)  # format check only
    return str(created_at).strip() > release_date


def is_on_release_day(created_at: Any, release_date: str = RELEASE_DATE) -> bool:
    """The edge case worth listing: created on the release day itself and
    therefore included by the literal rule."""
    return created_day(created_at) == release_date


def post_release_ids(
    rows: Iterable[Mapping[str, Any]], release_date: str = RELEASE_DATE
) -> list[str]:
    """Sorted instance ids of the rows that satisfy the rule."""
    return sorted(
        str(r["instance_id"]) for r in rows if is_post_release(r["created_at"], release_date)
    )


def pre_release_ids_in_month(
    rows: Iterable[Mapping[str, Any]], month: str, release_date: str = RELEASE_DATE
) -> list[str]:
    """Sorted instance ids created in ``month`` (``YYYY-MM``) that do NOT
    satisfy the rule — the clearly-labelled pre-release sensitivity list,
    which is never part of the clean subset. By construction the two lists
    partition the month's rows."""
    if not re.fullmatch(r"\d{4}-\d{2}", month):
        raise ValueError(f"month must be YYYY-MM, got {month!r}")
    return sorted(
        str(r["instance_id"])
        for r in rows
        if created_day(r["created_at"]).startswith(month)
        and not is_post_release(r["created_at"], release_date)
    )


def rule_text(release_date: str = RELEASE_DATE) -> str:
    return (
        f"created_at > '{release_date}' (string comparison on the upstream timestamp against "
        f"the Qwen3.6-27B release date; a task created at any time on {release_date} itself "
        "therefore counts as post-release)"
    )


# --------------------------------------------------------------------------- #
# SWE-bench-Live MultiLang
# --------------------------------------------------------------------------- #
def multilang_image_for(instance_id: str, platform: str = "linux") -> str:
    """The per-instance image exactly as `evaluation/evaluation.py:
    get_default_image_name` derives it in the vendored SWE-bench-Live checkout:
    ``__`` → ``_1776_`` (not a legal tag character), lower-cased, under the
    ``starryzhang`` Docker Hub namespace. Verified against the dataset's own
    ``docker_image`` column for every post-release row on 2026-10-18."""
    med = "x86_64" if platform == "linux" else "win"
    name = instance_id.replace("__", "_1776_").lower()
    return f"docker.io/{MULTILANG_IMAGE_NAMESPACE}/sweb.eval.{med}.{name}:latest"


def multilang_task(row: Mapping[str, Any], language: str, instances_path: str) -> dict[str, Any]:
    """One AgentTask row for a MultiLang instance.

    Same shape as the Verified converter (scripts/prepare_swe_bench_lite.py:
    to_agent_task): the prompt is the problem statement verbatim (mini's
    swebench.yaml wraps it in the <pr_description> template), no local
    validator command, scoring through ``metadata.validator``. New here:
    ``language`` (the HF split the row came from) so a language is visible on
    every task record, and ``created_at`` so the contamination rule can be
    re-audited from the task file alone.
    """
    if language not in MULTILANG_LANGUAGES:
        raise ValueError(f"unknown MultiLang language {language!r}")
    instance_id = str(row["instance_id"])
    image = multilang_image_for(instance_id)
    upstream_image = str(row.get("docker_image") or "")
    if upstream_image and upstream_image.lower() != image.split("@", 1)[0].removeprefix(
        "docker.io/"
    ).removesuffix(":latest"):
        # The dataset carries its own image column; a disagreement with the
        # derivation rule would mean the wrong container for this instance.
        raise ValueError(
            f"{instance_id}: dataset docker_image {upstream_image!r} != derived {image!r}"
        )
    return {
        "id": instance_id,
        "prompt": row["problem_statement"],
        "validator_timeout_seconds": MULTILANG_VALIDATOR_TIMEOUT_SECONDS,
        "metadata": {
            "validator": MULTILANG_VALIDATOR,
            "instances_path": instances_path,
            "image": image,
            "repo": row["repo"],
            "base_commit": row["base_commit"],
            "language": language,
            "created_at": str(row["created_at"]),
            "platform": "linux",
        },
    }


# --------------------------------------------------------------------------- #
# SWE-rebench leaderboard (Python)
# --------------------------------------------------------------------------- #
def rebench_image_for(row: Mapping[str, Any]) -> str:
    """The prebuilt image the dataset names for the instance. Taken from the
    row (``docker_image``; ``image_name`` is the same string) rather than
    derived, because the harness fork also reads ``image_name`` from the row —
    the two must agree. Refuses anything outside the ``swerebench`` namespace
    so a row cannot point the agent at an arbitrary image."""
    image = str(row.get("docker_image") or row.get("image_name") or "")
    expected_prefix = f"{REBENCH_IMAGE_NAMESPACE}/sweb.eval.x86_64."
    if not image.startswith(expected_prefix):
        raise ValueError(
            f"{row.get('instance_id')}: docker_image {image!r} is not under {expected_prefix}"
        )
    other = str(row.get("image_name") or image)
    if other != image:
        raise ValueError(
            f"{row.get('instance_id')}: docker_image {image!r} != image_name {other!r}"
        )
    # Fully qualified like the Verified tasks (`docker.io/swebench/...`), so
    # the adapter's `docker image inspect` and the launcher's preflight see one
    # spelling; the validator hands the pinned form back to the harness fork.
    return f"docker.io/{image}"


def rebench_task(row: Mapping[str, Any], instances_path: str) -> dict[str, Any]:
    install_config = row.get("install_config")
    if not isinstance(install_config, Mapping) or not install_config.get("test_cmd"):
        # The fork's _clean_install_config indexes install_config['test_cmd']
        # unconditionally; a row without it cannot be scored, so it must not
        # become a task that later scores zero.
        raise ValueError(f"{row.get('instance_id')}: install_config lacks test_cmd")
    return {
        "id": str(row["instance_id"]),
        "prompt": row["problem_statement"],
        "validator_timeout_seconds": REBENCH_VALIDATOR_TIMEOUT_SECONDS,
        "metadata": {
            "validator": REBENCH_VALIDATOR,
            "instances_path": instances_path,
            "image": rebench_image_for(row),
            "repo": row["repo"],
            "base_commit": row["base_commit"],
            "language": "python",
            "created_at": str(row["created_at"]),
            "version": str(row.get("version") or ""),
        },
    }


# --------------------------------------------------------------------------- #
# Id-list documents (committed under datasets/prepared/<id>/subsets/)
# --------------------------------------------------------------------------- #
def id_list_document(
    *,
    benchmark_id: str,
    name: str,
    ids: list[str],
    hf_repo: str,
    hf_revision: str,
    rule: str,
    written: str,
    **extra: Any,
) -> dict[str, Any]:
    """Same envelope as the Verified shards and wall-cut lists: ``ids`` plus
    a ``provenance`` block that states the selection rule in words."""
    return {
        "benchmark_id": benchmark_id,
        "name": name,
        "size": len(ids),
        "ids": list(ids),
        "provenance": {
            "kind": "date-rule subset",
            "rule": rule,
            "release_date": RELEASE_DATE,
            "hf_repo": hf_repo,
            "hf_revision": hf_revision,
            "written": written,
            **extra,
        },
    }


def per_language_counts(tasks: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for task in tasks:
        lang = str(task["metadata"].get("language", "?"))
        counts[lang] = counts.get(lang, 0) + 1
    return dict(sorted(counts.items()))
