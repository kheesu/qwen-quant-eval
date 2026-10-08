"""The decoding setup is part of a run's condition identity (2026-10-08).

Greedy decoding alone moved MBPP+ by 23 points (journal 08-03), yet a greedy
run and a preset run of the same benchmark used to share a condition_id, so a
`sampler` dimension now exists. Temperature 0 collapses to one label because
nothing else can change an argmax.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from qeval.config import resolve_experiment_config
from qeval.exports.long_format import _condition_fields
from qeval.suites.matrix import CONDITION_DIMENSIONS, condition_id, sampler_label

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = REPO_ROOT / "configs" / "experiments"


def test_sampler_is_a_condition_dimension() -> None:
    assert "sampler" in CONDITION_DIMENSIONS


def test_preset_label_is_readable_and_complete() -> None:
    generation = {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "frequency_penalty": None,
        "repetition_penalty": 1.0,
    }
    assert sampler_label(generation) == "t0.6-p0.95-k20-m0-pp0-rp1"


def test_unset_knobs_are_omitted_not_defaulted() -> None:
    """None means the engine default applied — a hidden input, which must stay
    distinguishable from a run that pinned the same value explicitly."""
    pinned = sampler_label({"temperature": 0.6, "top_p": 0.95, "top_k": 40})
    unset = sampler_label({"temperature": 0.6, "top_p": 0.95, "top_k": None})
    assert pinned != unset
    assert unset == "t0.6-p0.95"


def test_temperature_zero_is_greedy_whatever_else_is_set() -> None:
    assert sampler_label({"temperature": 0.0, "top_k": 1, "top_p": 1.0}) == "greedy"
    assert sampler_label({"temperature": 0, "top_k": 40, "min_p": 0.05}) == "greedy"


def test_greedy_and_preset_runs_of_one_benchmark_are_different_conditions() -> None:
    preset = resolve_experiment_config(EXPERIMENTS / "final_bf16_llama_cpp.yaml")
    preset_doc = yaml.safe_load(preset.model_dump_json())
    greedy_doc = yaml.safe_load(preset.model_dump_json())
    greedy_doc["generation"].update({"temperature": 0.0, "top_p": 1.0, "top_k": 1})
    a = _condition_fields(greedy_doc)
    b = _condition_fields(preset_doc)
    assert a["sampler"] == "greedy"
    assert b["sampler"] == "t0.6-p0.95-k20-m0-pp0-rp1"
    assert condition_id(a) != condition_id(b)
    assert {k: v for k, v in a.items() if k != "sampler"} == {
        k: v for k, v in b.items() if k != "sampler"
    }


def test_final_baseline_shares_the_ladder_sampler() -> None:
    """The final board must be on the same preset as the ladder cells it will
    be read against — the sampler is held constant across the whole project."""
    final = resolve_experiment_config(EXPERIMENTS / "final_bf16_llama_cpp.yaml")
    ladder = resolve_experiment_config(EXPERIMENTS / "qwen36_bf16_llama_cpp.yaml")
    final_doc = yaml.safe_load(final.model_dump_json())
    ladder_doc = yaml.safe_load(ladder.model_dump_json())
    assert _condition_fields(final_doc)["sampler"] == _condition_fields(ladder_doc)["sampler"]
