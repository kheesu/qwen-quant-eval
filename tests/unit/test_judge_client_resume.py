"""JudgeClient resume: recorded verdicts are reused, transport failures are retried."""

from __future__ import annotations

import json
from pathlib import Path

from qeval.judges.client import JudgeClient


def _client(raw_log: Path) -> JudgeClient:
    return JudgeClient(
        "http://127.0.0.1:9",
        "m",
        raw_log,
        api_style="openai",
        api_key=None,
        max_tokens=16,
        reasoning_budget=0,
        temperature=-1,
        timeout=1,
    )


def test_resume_skips_transport_failures_but_keeps_verdicts(tmp_path: Path) -> None:
    log = tmp_path / "raw.jsonl"
    rows = [
        {"call_id": "ok", "content": "{}", "error": None},
        {"call_id": "empty", "content": None, "error": None},
        {"call_id": "auth", "content": None, "error": "attempt 3: 401 Unauthorized"},
    ]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    client = _client(log)
    assert client._cache == {"ok": "{}", "empty": None}
