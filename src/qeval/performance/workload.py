"""Reproducible performance workloads (evaluation suite spec section 15.1).

Prompt length is controlled by repeating a fixed filler sentence a computed
number of times — an approximation of token count (word count proxy, same
caveat as elsewhere in this repository: the real Qwen tokenizer isn't wired
in yet). Good enough to get repeatable, ordered-by-length prompts; not a
substitute for exact token budgeting.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

SamplingMode = Literal["greedy", "sampled"]

_FILLER_SENTENCE = "The quick evaluation harness measures latency and throughput carefully."


class WorkloadSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt_length_words: int
    output_length_tokens: int
    concurrency: int = 1
    sampling_mode: SamplingMode = "greedy"
    warmup_count: int = 3
    measurement_count: int = 5


# Spec-recommended buckets (section 15.1). Not exhaustive — a WorkloadSpec can
# use any value; these are just the named reference points.
PROMPT_LENGTH_BUCKETS_WORDS: dict[str, int] = {
    "512": 400,
    "8k": 6000,
    "32k": 24000,
    "64k": 48000,
    "128k": 96000,
}
OUTPUT_LENGTH_BUCKETS_TOKENS: dict[str, int] = {"128": 128, "512": 512, "2k": 2048, "8k": 8192}
CONCURRENCY_LEVELS: list[int] = [1, 2, 4, 8, 16]


def build_prompt(word_count: int) -> str:
    filler_words = _FILLER_SENTENCE.split()
    repeats = max(1, word_count // len(filler_words) + 1)
    words = (filler_words * repeats)[:word_count]
    return " ".join(words)


def build_requests(spec: WorkloadSpec, example_id_prefix: str) -> list[dict[str, object]]:
    """One rendered-message payload per measurement repetition, ready to be
    wrapped into GenerationRequest by the caller."""
    prompt = build_prompt(spec.prompt_length_words)
    return [
        {"example_id": f"{example_id_prefix}-{i}", "prompt": prompt}
        for i in range(spec.warmup_count + spec.measurement_count)
    ]
