"""Judge provider interface (spec section 17.1)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from qeval.judges.schemas import JudgeRequest, JudgeResponse


class JudgeProvider(Protocol):
    provider_id: str

    def judge(self, requests: Sequence[JudgeRequest]) -> Sequence[JudgeResponse]: ...
