"""OpenAI-compatible judge caller with an append-only raw log.

Extracted verbatim from scripts/evaluations/judge_trace_pack.py (2026-08-19)
so the agent-trajectory judge driver shares one implementation. Every call is
recorded before it is interpreted; a rerun replays the log instead of
re-asking, so a crashed session resumes where it stopped and a finished one
is fully reproducible from the log alone — the raw log is the one
non-regenerable artifact (verdicts from an external non-deterministic API).
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx


class JudgeClient:
    def __init__(
        self,
        endpoint: str,
        model: str,
        raw_log: Path,
        *,
        api_style: str,
        api_key: str | None,
        max_tokens: int,
        reasoning_budget: int,
        temperature: float,
        timeout: float,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.raw_log = raw_log
        self.api_style = api_style
        self.max_tokens = max_tokens
        self.reasoning_budget = reasoning_budget
        self.temperature = temperature
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(timeout=timeout, headers=headers)
        self._log_lock = threading.Lock()
        self._cache: dict[str, str | None] = {}
        if raw_log.exists():
            for line in raw_log.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row.get("content") is None and row.get("error"):
                        # A transport failure (auth, rate limit, timeout) is not a
                        # verdict: leave it out of the cache so this run retries it.
                        continue
                    self._cache[row["call_id"]] = row.get("content")
            print(f"resuming: {len(self._cache)} calls already in {raw_log}")

    def complete(self, call_id: str, prompt: str) -> str | None:
        if call_id in self._cache:
            return self._cache[call_id]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.temperature >= 0:
            payload["temperature"] = self.temperature
        if self.api_style == "openai":
            payload["max_completion_tokens"] = self.max_tokens
        else:
            payload["max_tokens"] = self.max_tokens
            payload["reasoning_budget_tokens"] = self.reasoning_budget
        content: str | None = None
        error: str | None = None
        usage: dict[str, Any] | None = None
        for attempt in range(3):
            try:
                response = self._client.post(f"{self.endpoint}/chat/completions", json=payload)
                response.raise_for_status()
                body = response.json()
                message = body["choices"][0]["message"]
                content = message.get("content") or None
                usage = body.get("usage")
                error = None
                break
            except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                error = f"attempt {attempt + 1}: {exc}"
        with self._log_lock:
            with self.raw_log.open("a") as handle:
                handle.write(
                    json.dumps(
                        {
                            "call_id": call_id,
                            "content": content,
                            "error": error,
                            "usage": usage,
                            "timestamp": datetime.now(UTC).isoformat(),
                        }
                    )
                    + "\n"
                )
            self._cache[call_id] = content
        return content

    def prefetch(self, calls: dict[str, str], workers: int, label: str) -> None:
        """Resolve all outstanding calls through a thread pool.

        Calls are independent by construction — per-trace codes see one trace,
        and a pair's two orders are reconciled only after both return — so the
        only shared state is the log/cache, which is behind one lock. The
        assembly loops afterwards consume pure cache hits (workers=1 skips
        this entirely).
        """
        outstanding = {k: v for k, v in calls.items() if k not in self._cache}
        if workers <= 1 or not outstanding:
            return
        print(f"{label}: {len(outstanding)} calls across {workers} workers")
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(lambda item: self.complete(*item), outstanding.items()):
                done += 1
                if done % 25 == 0:
                    print(f"  {label}: {done}/{len(outstanding)}")
