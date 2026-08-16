#!/usr/bin/env python3
"""Drive the LLM judge over the blinded trace-pair pack.

Rebuilds the pack deterministically (same specs, salt and controls as
trace_annotation_pack.py — the documents on disk are never re-read), then:

1. codes every unique trace once against the rubric (per-trace prompts carry
   no pairing, so no position bias; traces shared between comparisons are
   judged once and reused),
2. runs each pair's forced choice twice with A/B swapped; only
   order-consistent verdicts count,
3. writes `judge_coding.<model>.csv` (blind rows, rubric column order),
   `judge_raw.<model>.jsonl` (every raw call, append-only — reruns resume
   from it) and `judge_report.<model>.md` (the pre-registered analysis,
   unblinded). Outputs are namespaced by judge model so one judge's resume
   log can never replay another's verdicts, and two judges' sheets can
   coexist for agreement checks.

The preferred judge is an INDEPENDENT API model (rubric amendment 2026-08-17)
— it is not a party to the comparison:

    export OPENAI_API_KEY=...   # read from the environment, never from config
    uv run python scripts/evaluations/judge_trace_pack.py \
      --api-style openai --endpoint https://api.openai.com/v1 --model gpt-4.1

The fallback, when no API access is available, is a local rung served on
llama.cpp (a stated limitation the report header then carries):

    CUDA_VISIBLE_DEVICES=5 .vendor/llama.cpp/build-cuda/bin/llama-server \
      -m models/qwen36-27b-gguf-bf16/BF16/Qwen3.6-27B-BF16-00001-of-00002.gguf \
      --port 8090 -ngl 99 -c 65536 --parallel 2
    uv run python scripts/evaluations/judge_trace_pack.py

`--api-style openai` sends `max_completion_tokens`, drops the llama.cpp-only
`reasoning_budget_tokens`, and authenticates with the key named by
`--api-key-env`. Reasoning-tier API models that reject a temperature can be
accommodated with `--temperature -1` (omit the field).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from qeval.analysis.paper_pack import ALL_SPECS, REFERENCE_RUNG, RUNGS
from qeval.analysis.trace_pairs import DEFAULT_SALT, TracePair, build_pairs
from qeval.judges.trace_pack import (
    JudgedPair,
    PairVerdict,
    TraceCodes,
    coding_row,
    csv_columns,
    pair_prompt,
    parse_verdict,
    per_trace_prompt,
    reconcile,
    render_judge_report,
)


class JudgeClient:
    """Minimal OpenAI-compatible chat caller with an append-only raw log.

    Every call is recorded before it is interpreted; a rerun replays the log
    instead of re-asking, so a crashed session resumes where it stopped and a
    finished one is fully reproducible from the log alone.
    """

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
        for attempt in range(3):
            try:
                response = self._client.post(f"{self.endpoint}/chat/completions", json=payload)
                response.raise_for_status()
                message = response.json()["choices"][0]["message"]
                content = message.get("content") or None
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
        assembly loops afterwards consume pure cache hits, keeping their logic
        identical to the sequential path (workers=1 skips this entirely).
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


def judge_pack(args: argparse.Namespace) -> None:
    spec = next((s for s in ALL_SPECS if s.benchmark_id == args.benchmark), None)
    if spec is None:
        raise SystemExit(f"no condition spec for {args.benchmark!r}")
    run_dirs = sorted(p for p in args.runs.iterdir() if p.is_dir())
    out_dir = args.output / spec.benchmark_id
    out_dir.mkdir(parents=True, exist_ok=True)

    comparisons = args.comparison or [r for r in RUNGS if r != args.reference]
    pairs: list[TracePair] = []
    for rung in comparisons:
        built, _ = build_pairs(
            run_dirs,
            spec,
            reference_rung=args.reference,
            comparison_rung=rung,
            controls_per_category=args.controls,
            salt=args.salt,
        )
        pairs.extend(built)
    print(f"{len(pairs)} pairs to judge")

    api_key = None
    if args.api_style == "openai":
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            raise SystemExit(
                f"--api-style openai needs the key in ${args.api_key_env} — keys are "
                "read from the environment, never from config or flags"
            )
    # Every output is namespaced by the judge model: a resume log must never
    # replay one judge's verdicts as another's, and two judges' sheets must be
    # able to coexist for agreement checks.
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", args.model)
    client = JudgeClient(
        args.endpoint,
        args.model,
        out_dir / f"judge_raw.{slug}.jsonl",
        api_style=args.api_style,
        api_key=api_key,
        max_tokens=args.max_tokens,
        reasoning_budget=args.reasoning_budget,
        temperature=args.temperature,
        timeout=args.timeout,
    )
    annotator = f"judge:{args.model}@{args.endpoint}"
    today = datetime.now(UTC).date().isoformat()

    # Prompts are deterministic functions of the pack, so both passes' calls
    # can be enumerated up front and resolved concurrently; the assembly loops
    # below then consume pure cache hits.
    trace_calls: dict[str, str] = {}
    pair_calls: dict[str, str] = {}
    for pair in pairs:
        for trace in (pair.reference, pair.comparison):
            trace_calls.setdefault(
                f"trace:{trace.rung}:{trace.example_id}",
                per_trace_prompt(
                    pair.prompt,
                    trace.reasoning_text,
                    trace.answer_text,
                    max_chars=args.trace_chars,
                ),
            )
        first = pair.reference if pair.reference_is_a else pair.comparison
        second = pair.comparison if pair.reference_is_a else pair.reference
        for order, (side_a, side_b) in (("normal", (first, second)), ("reversed", (second, first))):
            pair_calls[f"pair:{pair.pack_id}:{order}"] = pair_prompt(
                pair.prompt,
                side_a.reasoning_text,
                side_a.answer_text,
                side_b.reasoning_text,
                side_b.answer_text,
                max_chars=args.pair_chars,
            )
    client.prefetch({**trace_calls, **pair_calls}, args.workers, "judging")

    # Pass 1 — per-trace codes, one call per unique (rung, example) trace.
    trace_codes: dict[tuple[str, str], TraceCodes | None] = {}
    for pair in pairs:
        for trace in (pair.reference, pair.comparison):
            key = (trace.rung, trace.example_id)
            if key in trace_codes:
                continue
            content = client.complete(
                f"trace:{trace.rung}:{trace.example_id}",
                per_trace_prompt(
                    pair.prompt,
                    trace.reasoning_text,
                    trace.answer_text,
                    max_chars=args.trace_chars,
                ),
            )
            verdict = parse_verdict(content, TraceCodes) if content else None
            trace_codes[key] = verdict if isinstance(verdict, TraceCodes) else None

    # Pass 2 — pair forced choice, both orders.
    rows: list[dict[str, str]] = []
    judged: list[JudgedPair] = []
    for pair in pairs:
        first = pair.reference if pair.reference_is_a else pair.comparison
        second = pair.comparison if pair.reference_is_a else pair.reference
        orders: dict[str, PairVerdict | None] = {}
        for order, (side_a, side_b) in (("normal", (first, second)), ("reversed", (second, first))):
            content = client.complete(
                f"pair:{pair.pack_id}:{order}",
                pair_prompt(
                    pair.prompt,
                    side_a.reasoning_text,
                    side_a.answer_text,
                    side_b.reasoning_text,
                    side_b.answer_text,
                    max_chars=args.pair_chars,
                ),
            )
            verdict = parse_verdict(content, PairVerdict) if content else None
            orders[order] = verdict if isinstance(verdict, PairVerdict) else None

        outcomes = {
            field: reconcile(
                orders["normal"],
                orders["reversed"],
                reference_is_a=pair.reference_is_a,
                field=field,
            )
            for field in ("better_calibrated", "stronger_reasoning")
        }
        codes_ref = trace_codes[(pair.reference.rung, pair.example_id)]
        codes_cmp = trace_codes[(pair.comparison.rung, pair.example_id)]
        codes_a, codes_b = (codes_ref, codes_cmp) if pair.reference_is_a else (codes_cmp, codes_ref)
        rows.append(
            coding_row(
                pair,
                codes_a,
                codes_b,
                outcomes["better_calibrated"],
                outcomes["stronger_reasoning"],
                annotator=annotator,
                date=today,
            )
        )
        judged.append(
            JudgedPair(
                pack_id=pair.pack_id,
                comparison=f"{pair.reference.rung}-vs-{pair.comparison.rung}",
                category=pair.category,
                reference_passed=pair.reference.passed,
                comparison_passed=pair.comparison.passed,
                reference_codes=codes_ref,
                comparison_codes=codes_cmp,
                better_calibrated=outcomes["better_calibrated"],
                stronger_reasoning=outcomes["stronger_reasoning"],
            )
        )

    coding_path = out_dir / f"judge_coding.{slug}.csv"
    with coding_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_columns())
        writer.writeheader()
        writer.writerows(rows)

    judge_note = (
        "The judge is an independent API model — not a rung of this ladder."
        if args.api_style == "openai"
        else "The judge model is the reference rung itself, a stated limitation: "
        "it may prefer traces that resemble its own."
    )
    report = render_judge_report(
        judged,
        target_comparison=f"{args.reference}-vs-{args.target}",
        judge_identity=annotator,
        judge_note=judge_note,
    )
    report_path = out_dir / f"judge_report.{slug}.md"
    report_path.write_text(report)
    print(f"wrote {coding_path} ({len(rows)} rows) and {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8090/v1")
    parser.add_argument("--model", default="qwen36-27b-gguf-bf16")
    parser.add_argument(
        "--api-style",
        choices=["local", "openai"],
        default="local",
        help="openai: Authorization header, max_completion_tokens, no llama.cpp extras",
    )
    parser.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="name of the environment variable holding the API key (openai style only)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="sampling temperature; negative omits the field (reasoning-tier API models)",
    )
    parser.add_argument("--benchmark", default="livecodebench")
    parser.add_argument("--reference", default=REFERENCE_RUNG)
    parser.add_argument("--comparison", action="append")
    parser.add_argument("--target", default="IQ2_M", help="the significant comparison rung")
    parser.add_argument("--controls", type=int, default=6)
    parser.add_argument("--salt", default=DEFAULT_SALT)
    parser.add_argument("--trace-chars", type=int, default=24000)
    parser.add_argument("--pair-chars", type=int, default=16000)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--reasoning-budget", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="concurrent judge calls (1 = sequential; calls are independent by construction)",
    )
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("reports/trace_pairs"))
    judge_pack(parser.parse_args())


if __name__ == "__main__":
    main()
