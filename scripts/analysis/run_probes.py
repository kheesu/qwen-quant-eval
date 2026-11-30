"""Experiment 1, step 2: replay probe prefixes against a served responder.

Sends each probe's prefix to an OpenAI-compatible endpoint with mini's exact
BASH_TOOL schema and the board's official sampler preset, asking for N
independent samples of the next action.

Deliberate difference from the board, recorded: the board pinned
``seed=42`` on every call, which would make N samples from one fixed prefix
identical. The probe needs the sampling *distribution* over next actions, so
no seed is sent and N samples are drawn in one request (shared prefill).

Resumable: probe ids already present in the output file are skipped.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]

# minisweagent.models.utils.actions_toolcall.BASH_TOOL, verbatim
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

# resolved_config.yaml of the final board, generation section
PRESET = {
    "temperature": 0.6,
    "top_p": 0.95,
    "presence_penalty": 0.0,
}
EXTRA_BODY = {"top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0}


def with_nudge(messages: list[dict], nudge: str | None) -> list[dict]:
    """Append an intervention line to the final observation.

    Every probe prefix ends on a `tool` message holding the last command's
    output, so appending there leaves the message count and every role
    identical to the baseline: the ONLY difference between the intervened and
    unintervened arms is this text. A separate trailing message would instead
    change the conversation shape, and the paired contrast would no longer
    isolate the intervention.
    """
    if not nudge:
        return messages
    out = [dict(m) for m in messages]
    tail = out[-1]
    tail["content"] = f"{tail.get('content') or ''}\n\n{nudge}"
    return out


async def one(
    client: httpx.AsyncClient,
    probe: dict,
    *,
    base: str,
    model: str,
    n: int,
    max_tokens: int,
    sem: asyncio.Semaphore,
    nudge: str | None = None,
) -> dict:
    payload = {
        "model": model,
        "messages": with_nudge(probe["prefix_messages"], nudge),
        "tools": [BASH_TOOL],
        "n": n,
        "max_tokens": max_tokens,
        **PRESET,
        **EXTRA_BODY,
    }
    async with sem:
        t0 = time.monotonic()
        try:
            r = await client.post(f"{base}/v1/chat/completions", json=payload, timeout=1800)
            r.raise_for_status()
            body = r.json()
            err = None
        except Exception as e:  # recorded, never silently dropped
            body, err = None, f"{type(e).__name__}: {e}"
        dt = time.monotonic() - t0

    samples = []
    if body:
        for ch in body.get("choices", []):
            msg = ch.get("message") or {}
            calls = msg.get("tool_calls") or []
            cmds = []
            for c in calls:
                fn = c.get("function") or {}
                try:
                    cmds.append(json.loads(fn.get("arguments") or "{}").get("command"))
                except Exception:
                    cmds.append(None)
            # Deliberation length. vLLM strips the closing </think> even
            # with no reasoning parser set, so thinking and the THOUGHT
            # preamble cannot be separated reliably -- and both precede the
            # action, so they are measured together as one quantity. The
            # board baseline is computed the same way
            # (len(reasoning_content) + len(content)) to stay comparable.
            text = msg.get("content") or ""
            samples.append(
                {
                    "finish_reason": ch.get("finish_reason"),
                    "commands": cmds,
                    "pre_action_chars": len(text),
                    "text": text[:2500],
                }
            )

    usage = (body or {}).get("usage") or {}
    return {
        "probe_id": probe["probe_id"],
        "nudge": nudge,
        "state_rung": probe["state_rung"],
        "seed": probe["seed"],
        "instance_id": probe["instance_id"],
        "offset": probe["offset"],
        "probe_step": probe["probe_step"],
        "source_action": probe["source_action"],
        "gold_edit_step": probe["gold_edit_step"],
        "samples": samples,
        "error": err,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "seconds": round(dt, 2),
    }


async def main_async(args: argparse.Namespace) -> None:
    nudge = args.nudge_file.read_text().strip() if args.nudge_file else None
    if nudge:
        print(f"INTERVENTION ARM, nudge ({len(nudge)} chars):\n  {nudge}\n")

    probes = [json.loads(line) for line in args.probes.open()]
    if args.state_rungs:
        probes = [p for p in probes if p["state_rung"] in args.state_rungs]
    if args.min_distance_to_edit:
        probes = [
            p
            for p in probes
            if p.get("gold_edit_step") is not None
            and p["gold_edit_step"] - p["probe_step"] >= args.min_distance_to_edit
        ]
    if args.max_distance_to_edit:
        # Only probes the outcome can fire from: gold edits happen almost only
        # within 1-2 steps of where the original trajectory committed.
        probes = [
            p
            for p in probes
            if p.get("gold_edit_step") is not None
            and p["gold_edit_step"] - p["probe_step"] <= args.max_distance_to_edit
        ]

    done: set[str] = set()
    if args.out.is_file():
        for line in args.out.open():
            with contextlib.suppress(Exception):
                done.add(json.loads(line)["probe_id"])
    todo = [p for p in probes if p["probe_id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(probes)} probes, {len(done)} already done, running {len(todo)}")
    if not todo:
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.monotonic()
    completed = 0

    async with httpx.AsyncClient() as client:
        with args.out.open("a") as fh:
            tasks = [
                one(
                    client,
                    p,
                    base=args.base,
                    model=args.model,
                    n=args.n,
                    max_tokens=args.max_tokens,
                    sem=sem,
                    nudge=nudge,
                )
                for p in todo
            ]
            for fut in asyncio.as_completed(tasks):
                row = await fut
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                completed += 1
                if completed % 10 == 0 or completed == len(todo):
                    el = time.monotonic() - t0
                    rate = completed / el
                    eta = (len(todo) - completed) / rate / 60 if rate else 0
                    errs = 1 if row.get("error") else 0
                    print(
                        f"  {completed}/{len(todo)}  {el / 60:.1f} min elapsed  "
                        f"{rate * 60:.1f} probes/min  ETA {eta:.0f} min"
                        + ("  (last had an error)" if errs else "")
                    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probes", type=Path, default=ROOT / "reports/exp1_state_swap/probes.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", default="http://127.0.0.1:8283")
    ap.add_argument("--model", default="qwen3.6-27b")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--state-rungs", nargs="*", default=[])
    ap.add_argument(
        "--nudge-file",
        type=Path,
        default=None,
        help=(
            "File holding an intervention line appended to each probe's final "
            "observation. Omit for the unintervened arm. The text is recorded in "
            "every output row so an arm can never be confused with the baseline."
        ),
    )
    ap.add_argument("--max-distance-to-edit", type=int, default=0)
    ap.add_argument(
        "--min-distance-to-edit",
        type=int,
        default=0,
        help=(
            "Keep only probes at least this many steps before the trajectory's real "
            "gold edit -- i.e. where committing now is PREMATURE. Used to falsify an "
            "intervention: a nudge that genuinely improves calibration should do "
            "nothing here, while a blunt always-edit bias will raise the edit rate."
        ),
    )
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
