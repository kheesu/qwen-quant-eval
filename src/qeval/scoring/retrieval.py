"""Long-context retrieval correctness (evaluation suite spec sections 12.1,
12.3, 23). Pure functions: does the response actually surface the target
fact(s) planted in the context, regardless of surrounding prose.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalScore:
    found_count: int
    expected_count: int
    all_found: bool
    missing: list[str]


def score_retrieval(response_text: str, retrieval_targets: list[str]) -> RetrievalScore:
    normalized_response = response_text.lower()
    missing = [t for t in retrieval_targets if t.lower() not in normalized_response]
    found = len(retrieval_targets) - len(missing)
    return RetrievalScore(
        found_count=found,
        expected_count=len(retrieval_targets),
        all_found=not missing,
        missing=missing,
    )
