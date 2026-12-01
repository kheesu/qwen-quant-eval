"""Phase 2.3: Engine-parity probe runner for llama-server (n=1 loop per sample).

Selects a deterministic stratified subset of near-commit Exp 1 probes (up to
``--per-instance`` probes per instance across all available instances) and
samples ``--n`` independent next actions per probe using ``n=1`` requests
(compatible with llama.cpp's OpenAI server, which does not batch ``n > 1``).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[2]

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a bash command",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The bash command to execute",
                }
            },
            "required": ["command"],
        },
    },
}

PRESET = {
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repeat_penalty": 1.0,
}


def select_stratified(probes_path: Path, per_instance: int) -> list[dict[str, Any]]:
    by_inst: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ln in probes_path.open(encoding="utf-8"):
        row = json.loads(ln)
        if row["state_rung"] not in ("BF16", "IQ2_M"):
            continue
        ge = row.get("gold_edit_step")
        if ge is None or (ge - row["probe_step"]) > 2:
            continue
        by_inst[row["instance_id"]].append(row)

    selected: list[dict[str, Any]] = []
    for iid in sorted(by_inst):
        cands = sorted(
            by_inst[iid],
            key=lambda r: (r["gold_edit_step"] - r["probe_step"], r["state_rung"], r["probe_id"]),
        )
        # Interleave BF16 and IQ2_M states so both state rungs are represented per instance
        bf = [c for c in cands if c["state_rung"] == "BF16"]
        iq = [c for c in cands if c["state_rung"] == "IQ2_M"]
        merged: list[dict[str, Any]] = []
        for i in range(max(len(bf), len(iq))):
            if i < len(bf):
                merged.append(bf[i])
            if i < len(iq):
                merged.append(iq[i])
        selected.extend(merged[:per_instance])
    return selected


async def one_probe(
    client: httpx.AsyncClient,
    probe: dict[str, Any],
    *,
    base: str,
    model: str,
    n: int,
    max_tokens: int,
    sem: asyncio.Semaphore,
) -> dict[str, Any]:
    samples = []
    err = None
    t0 = time.monotonic()
    prompt_tokens = 0
    completion_tokens = 0

    for _ in range(n):
        payload = {
            "model": model,
            "messages": probe["prefix_messages"],
            "tools": [BASH_TOOL],
            "max_tokens": max_tokens,
            **PRESET,
        }
        async with sem:
            try:
                r = await client.post(f"{base}/v1/chat/completions", json=payload, timeout=1800)
                r.raise_for_status()
                body = r.json()
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                continue
        ch = (body.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        calls = msg.get("tool_calls") or []
        cmds = []
        for c in calls:
            fn = c.get("function") or {}
            try:
                cmds.append(json.loads(fn.get("arguments") or "{}").get("command"))
            except Exception:
                cmds.append(None)
        reasoning = msg.get("reasoning_content") or ""
        content = msg.get("content") or ""
        pre_text = (reasoning + "\n" + content).strip() if reasoning else content
        samples.append(
            {
                "finish_reason": ch.get("finish_reason"),
                "commands": cmds,
                "pre_action_chars": len(pre_text),
                "text": pre_text[:2500],
            }
        )
        usage = body.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens") or prompt_tokens
        completion_tokens += usage.get("completion_tokens") or 0

    return {
        "probe_id": probe["probe_id"],
        "nudge": None,
        "state_rung": probe["state_rung"],
        "seed": probe["seed"],
        "instance_id": probe["instance_id"],
        "offset": probe["offset"],
        "probe_step": probe["probe_step"],
        "source_action": probe["source_action"],
        "gold_edit_step": probe["gold_edit_step"],
        "samples": samples,
        "error": err if not samples else None,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "seconds": round(time.monotonic() - t0, 2),
    }


async def main_async(args: argparse.Namespace) -> None:
    probes = select_stratified(args.probes, args.per_instance)
    done: set[str] = set()
    if args.out.exists():
        for ln in args.out.open(encoding="utf-8"):
            if ln.strip():
                done.add(json.loads(ln)["probe_id"])
    todo = [p for p in probes if p["probe_id"] not in done]
    print(
        f"llama.cpp parity [{args.out.name}]: {len(probes)} tot, {len(done)} done, {len(todo)} todo"
    )
    if not todo:
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.monotonic()
    completed = 0
    async with httpx.AsyncClient() as client:
        with args.out.open("a", encoding="utf-8") as fh:
            tasks = [
                one_probe(
                    client,
                    p,
                    base=args.base,
                    model=args.model,
                    n=args.n,
                    max_tokens=args.max_tokens,
                    sem=sem,
                )
                for p in todo
            ]
            for fut in asyncio.as_completed(tasks):
                row = await fut
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                completed += 1
                if completed % 5 == 0 or completed == len(todo):
                    el = time.monotonic() - t0
                    rate = completed / el * 60 if el else 0
                    print(
                        f"  {completed}/{len(todo)}  {el / 60:.1f} min  {rate:.1f} probes/min",
                        flush=True,
                    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--probes", type=Path, default=ROOT / "reports/exp1_state_swap/probes_edit.jsonl"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", default="qwen3.6-27b")
    ap.add_argument("--per-instance", type=int, default=3)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--concurrency", type=int, default=2)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
