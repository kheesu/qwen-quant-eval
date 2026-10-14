"""The Qwen3.6 experiments must all sample identically, using the parameters
the model card specifies for thinking-mode coding.

Two separate failures motivate this:

1. Greedy decoding (temperature 0.0) is what Qwen explicitly warns against —
   "greedy decoding ... can lead to performance degradation and endless
   repetitions". Measured on 2026-08-02 at a 128k output budget, MBPP+ still
   truncated 48% of items and 93% of those truncations were degenerate loops.
2. If two quantizations sample differently, a precision comparison is partly
   measuring loop propensity instead of precision. The sampler is part of the
   condition and has to be held constant.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from qeval.config import resolve_experiment_config

REPO_ROOT = Path(__file__).resolve().parents[2]

# Qwen3.6-27B model card, "thinking mode, precise coding tasks".
OFFICIAL_CODING_PRESET = {
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}

# All six ladder rungs. The lowest three were unguarded while the published
# result spans BF16 to IQ2_M — so the claim "the sampler is held constant across
# the ladder" was enforced for half of it and taken on trust for the half where
# the only significant finding lives.
QWEN_EXPERIMENTS = [
    "qwen36_bf16_llama_cpp.yaml",
    "qwen36_q8_llama_cpp.yaml",
    "qwen36_q4_llama_cpp.yaml",
    "qwen36_q3_llama_cpp.yaml",
    "qwen36_iq3xs_llama_cpp.yaml",
    "qwen36_iq2m_llama_cpp.yaml",
]

# Off-condition on purpose: the IQ2_M re-measurement at a 2.5x thinking budget
# and the model's own 262144 context. It must still sample identically — the
# budget is the only thing that was allowed to change.
OFF_CONDITION_EXPERIMENTS = ["qwen36_iq2m_bigctx_llama_cpp.yaml"]

# The final SWE-bench Verified board (2026-10-08 baseline, 10-11 rungs). Greedy
# was considered for determinism and rejected; every rung stays on the preset.
FINAL_EXPERIMENTS = [
    "final_bf16_llama_cpp.yaml",
    "final_q8_llama_cpp.yaml",
    "final_q4km_llama_cpp.yaml",
    "final_iq2m_llama_cpp.yaml",
]


@pytest.mark.parametrize(
    "config_name", QWEN_EXPERIMENTS + OFF_CONDITION_EXPERIMENTS + FINAL_EXPERIMENTS
)
def test_experiment_uses_the_official_coding_preset(config_name: str) -> None:
    resolved = resolve_experiment_config(REPO_ROOT / "configs" / "experiments" / config_name)
    generation = resolved.generation
    actual = {field: getattr(generation, field) for field in OFFICIAL_CODING_PRESET}
    assert actual == OFFICIAL_CODING_PRESET


def test_all_quantizations_sample_identically() -> None:
    """The whole point of the study is that precision is the only thing that
    varies between these runs."""
    presets = {}
    for config_name in QWEN_EXPERIMENTS + OFF_CONDITION_EXPERIMENTS:
        generation = resolve_experiment_config(
            REPO_ROOT / "configs" / "experiments" / config_name
        ).generation
        presets[config_name] = tuple(
            getattr(generation, field) for field in sorted(OFFICIAL_CODING_PRESET)
        )
    assert len(set(presets.values())) == 1, presets


def test_the_ladder_shares_one_output_budget_and_context() -> None:
    """Output budget dominates measured code accuracy — a stale 32768 on BF16
    and 2048 on Q4 would each have compared precisions at different budgets.
    Both were caught by hand on 2026-08-09; this is the standing check."""
    budgets = {}
    for config_name in QWEN_EXPERIMENTS:
        generation = resolve_experiment_config(
            REPO_ROOT / "configs" / "experiments" / config_name
        ).generation
        budgets[config_name] = (generation.max_output_tokens, generation.context_length)
    assert len(set(budgets.values())) == 1, budgets


def test_every_ladder_rung_has_an_experiment_config() -> None:
    """The published board spans six rungs; a missing config means a rung that
    cannot be re-run."""
    quantizations = set()
    for config_name in QWEN_EXPERIMENTS:
        resolved = resolve_experiment_config(REPO_ROOT / "configs" / "experiments" / config_name)
        quantizations.add(resolved.model.quantization)
    assert quantizations == {"BF16", "Q8_0", "Q4_K_M", "Q3_K_M", "IQ3_XS", "IQ2_M"}


def test_final_rungs_differ_from_the_baseline_only_in_the_model() -> None:
    """The final board's claim is 'only precision changed'. Everything the run
    records about generation — sampler, budgets, context, concurrency, KV,
    MTP, reasoning budget — must be byte-identical across the four rungs, and
    the model pins must be the ladder's."""
    resolved = {
        name: resolve_experiment_config(REPO_ROOT / "configs" / "experiments" / name)
        for name in FINAL_EXPERIMENTS
    }
    generations = {name: r.generation.model_dump() for name, r in resolved.items()}
    baseline = generations["final_bf16_llama_cpp.yaml"]
    assert all(g == baseline for g in generations.values()), generations
    assert {r.model.quantization for r in resolved.values()} == {"BF16", "Q8_0", "Q4_K_M", "IQ2_M"}
    assert all(r.benchmark.id == "swe-bench-verified" for r in resolved.values())
    assert all("final" in r.experiment.tags for r in resolved.values())
    ladder = {
        "final_q8_llama_cpp.yaml": "qwen36_q8_llama_cpp.yaml",
        "final_q4km_llama_cpp.yaml": "qwen36_q4_llama_cpp.yaml",
        "final_iq2m_llama_cpp.yaml": "qwen36_iq2m_llama_cpp.yaml",
        "final_bf16_llama_cpp.yaml": "qwen36_bf16_llama_cpp.yaml",
    }
    for final, source in ladder.items():
        src = resolve_experiment_config(REPO_ROOT / "configs" / "experiments" / source)
        assert resolved[final].model == src.model, final
