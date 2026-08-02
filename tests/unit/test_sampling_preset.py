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

QWEN_EXPERIMENTS = [
    "qwen36_bf16_llama_cpp.yaml",
    "qwen36_q4_llama_cpp.yaml",
    "qwen36_q8_llama_cpp.yaml",
]


@pytest.mark.parametrize("config_name", QWEN_EXPERIMENTS)
def test_experiment_uses_the_official_coding_preset(config_name: str) -> None:
    resolved = resolve_experiment_config(REPO_ROOT / "configs" / "experiments" / config_name)
    generation = resolved.generation
    actual = {field: getattr(generation, field) for field in OFFICIAL_CODING_PRESET}
    assert actual == OFFICIAL_CODING_PRESET


def test_all_quantizations_sample_identically() -> None:
    """The whole point of the study is that precision is the only thing that
    varies between these runs."""
    presets = {}
    for config_name in QWEN_EXPERIMENTS:
        generation = resolve_experiment_config(
            REPO_ROOT / "configs" / "experiments" / config_name
        ).generation
        presets[config_name] = tuple(
            getattr(generation, field) for field in sorted(OFFICIAL_CODING_PRESET)
        )
    assert len(set(presets.values())) == 1, presets
