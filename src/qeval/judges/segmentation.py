"""Deterministic reasoning-trace segmentation (evaluation suite spec section
14.1), run *before* any API judging. Preference order: explicit numbered
steps, then paragraph boundaries, then sentences. Model-assisted segmentation
is explicitly a last resort and is not implemented here — every method below
is a pure, deterministic function of the text.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SegmentationMethod = Literal["numbered_steps", "paragraphs", "sentences"]
SEGMENTATION_VERSION = "1"

_NUMBERED_STEP = re.compile(r"(?m)^\s*(?:step\s*)?(\d+)[.):]\s+", re.IGNORECASE)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


class TraceSegment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    index: int
    text: str
    char_start: int
    char_end: int


class SegmentedTrace(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    original_trace: str
    segments: list[TraceSegment] = Field(default_factory=list)
    method: SegmentationMethod
    segmentation_version: str = SEGMENTATION_VERSION


def _segment_by_numbered_steps(text: str) -> list[TraceSegment] | None:
    matches = list(_NUMBERED_STEP.finditer(text))
    if len(matches) < 2:
        return None
    segments = []
    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        segments.append(
            TraceSegment(index=i, text=text[start:end].strip(), char_start=start, char_end=end)
        )
    return segments


def _segment_by_paragraphs(text: str) -> list[TraceSegment] | None:
    parts = re.split(r"\n\s*\n", text)
    parts = [p for p in parts if p.strip()]
    if len(parts) < 2:
        return None
    segments = []
    cursor = 0
    for i, part in enumerate(parts):
        start = text.index(part, cursor)
        end = start + len(part)
        cursor = end
        segments.append(TraceSegment(index=i, text=part.strip(), char_start=start, char_end=end))
    return segments


def _segment_by_sentences(text: str) -> list[TraceSegment]:
    sentences = [s for s in _SENTENCE_SPLIT.split(text.strip()) if s.strip()]
    segments = []
    cursor = 0
    for i, sentence in enumerate(sentences):
        start = text.index(sentence, cursor)
        end = start + len(sentence)
        cursor = end
        segments.append(
            TraceSegment(index=i, text=sentence.strip(), char_start=start, char_end=end)
        )
    return segments


def segment_trace(text: str) -> SegmentedTrace:
    numbered = _segment_by_numbered_steps(text)
    if numbered is not None:
        return SegmentedTrace(original_trace=text, segments=numbered, method="numbered_steps")
    paragraphs = _segment_by_paragraphs(text)
    if paragraphs is not None:
        return SegmentedTrace(original_trace=text, segments=paragraphs, method="paragraphs")
    return SegmentedTrace(
        original_trace=text, segments=_segment_by_sentences(text), method="sentences"
    )
