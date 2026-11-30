"""Experiment 1, step 1: build the state-swap probe set (CPU only).

A probe is a real trajectory's own ``messages`` array truncated immediately
before one assistant call that falls inside the delay window
(``first_gold_view_step`` -> ``first_gold_edit_step``). Replaying that prefix
asks a responder: *from this exact state, what do you do next?*

Because every probe point sits strictly before the source model's own first
gold edit, the source model demonstrably did NOT edit there. So the
responder==source cells are a built-in validity check: they should reproduce
a low edit rate.

Probe points are fixed offsets from the gold view, never raw step indices --
IQ2_M trajectories run longer (median 50 steps vs BF16's 40), so indexing by
position would confound state quality with how far along the run is.

Output: probes.jsonl, one row per (rung, seed, instance, offset).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qeval.analysis.trajectory_steps import parse_steps

ROOT = Path(__file__).resolve().parents[2]
OFFSETS = (1, 3, 6)

# mini re-prompts the model when a response carried no usable tool call. A
# prefix ending on one of those is the model answering a format complaint,
# not deciding whether to commit to an edit, so those states are excluded
# (16 of 1166 in the board, 1.4%).
FORMAT_ERROR_MARKERS = (
    "at least one tool call",
    "No tool calls found",
    "Error parsing tool call",
    "Missing 'command' argument",
    "Unknown tool",
)


def is_format_retry(message: dict) -> bool:
    text = str(message.get("content") or "")
    return any(m in text for m in FORMAT_ERROR_MARKERS)


def nth_assistant_index(messages: list[dict], n: int) -> int | None:
    """Index in ``messages`` of the n-th assistant message (1-based n)."""
    seen = 0
    for i, m in enumerate(messages):
        if m.get("role") == "assistant":
            seen += 1
            if seen == n:
                return i
    return None


def strip_extra(messages: list[dict]) -> list[dict]:
    """Render the prefix so the served prompt matches the board's.

    mini sends every key except ``extra``, and on llama.cpp the chat template
    took prior-turn thinking from ``message.reasoning_content``. **vLLM drops
    ``reasoning_content`` from request messages**, so that branch never fires
    and the rendered prompt comes out with empty ``<think>`` blocks -- in one
    checked probe, 4 assistant turns carrying 782/152/2460/6550 chars of
    thinking all rendered empty, and the responder then produced no thinking
    at all (the board thinks on 100% of its assistant messages).

    The template's documented fallback is to parse the block out of
    ``content`` when ``reasoning_content`` is not a string, which renders
    byte-identically to the llama.cpp path. So the thinking is inlined into
    ``content`` and ``reasoning_content`` is dropped, making the intent
    unambiguous for any engine.
    """
    out = []
    for m in messages:
        msg = {k: v for k, v in m.items() if k != "extra"}
        if msg.get("role") == "assistant":
            reasoning = (msg.pop("reasoning_content", None) or "").strip()
            if reasoning:
                body = msg.get("content") or ""
                msg["content"] = f"<think>\n{reasoning}\n</think>\n\n{body}"
        out.append(msg)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", type=Path, default=ROOT / "reports/final_verified/features.jsonl")
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/exp1_state_swap/probes.jsonl")
    ap.add_argument("--rungs", nargs="+", default=["BF16", "IQ2_M", "Q4_K_M"])
    ap.add_argument("--profile", default="calls75-wall3600s-tools300")
    ap.add_argument(
        "--anchor",
        choices=("view", "edit"),
        default="view",
        help=(
            "view: cut at first_gold_view_step + offset (the original cut; most such "
            "probes land 9-11 steps before the trajectory's real gold edit, where "
            "P(next action is the gold edit) is 0). edit: cut at "
            "first_gold_edit_step - offset, i.e. the steps immediately before the "
            "trajectory actually committed, which is the only band where the outcome fires."
        ),
    )
    ap.add_argument("--offsets", type=int, nargs="+", default=None)
    args = ap.parse_args()
    offsets = (
        tuple(args.offsets) if args.offsets else ((1, 2, 3) if args.anchor == "edit" else OFFSETS)
    )

    rows = [json.loads(line) for line in args.features.open()]
    rows = [r for r in rows if r["profile"] == args.profile and r["rung"] in args.rungs]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped: dict[str, int] = {}
    per_cell: dict[tuple[str, int], int] = {}

    with args.out.open("w") as fh:
        for r in rows:
            view = r["first_gold_view_step"]
            edit = r["first_gold_edit_step"]
            if view is None:
                skipped["no_gold_view"] = skipped.get("no_gold_view", 0) + 1
                continue
            window_end = edit if edit is not None else r["n_steps"]
            if window_end <= view + 1:
                skipped["window_too_short"] = skipped.get("window_too_short", 0) + 1
                continue

            traj = args.runs / r["run_id"] / f"trajectory_{r['instance_id']}.json"
            if not traj.is_file():
                skipped["trajectory_missing"] = skipped.get("trajectory_missing", 0) + 1
                continue
            native = json.loads(traj.read_text())["native_trajectory"]
            messages = native["messages"]
            steps = parse_steps(native)
            by_index = {s.index: s for s in steps}

            if args.anchor == "edit" and edit is None:
                skipped["no_gold_edit"] = skipped.get("no_gold_edit", 0) + 1
                continue

            for off in offsets:
                if args.anchor == "edit":
                    k = edit - off
                    # must still be inside the delay window: after the gold view
                    if k <= view:
                        continue
                else:
                    k = view + off
                    if k >= window_end:  # must sit strictly inside the delay window
                        continue
                cut = nth_assistant_index(messages, k)
                if cut is None or cut == 0:
                    continue
                prefix = strip_extra(messages[:cut])
                if prefix[-1].get("role") not in ("tool", "user"):
                    # the next turn must genuinely be the model's
                    continue
                if is_format_retry(prefix[-1]):
                    skipped["format_retry"] = skipped.get("format_retry", 0) + 1
                    continue
                truth = by_index.get(k)
                fh.write(
                    json.dumps(
                        {
                            "probe_id": (
                                f"{r['rung']}|{r['seed']}|{r['instance_id']}|"
                                + (f"-{off}" if args.anchor == "edit" else f"+{off}")
                            ),
                            "anchor": args.anchor,
                            "state_rung": r["rung"],
                            "seed": r["seed"],
                            "instance_id": r["instance_id"],
                            "offset": -off if args.anchor == "edit" else off,
                            "probe_step": k,
                            "gold_view_step": view,
                            "gold_edit_step": edit,
                            "window_end": window_end,
                            "n_steps": r["n_steps"],
                            "source_action": truth.action if truth else None,
                            "source_command": (truth.command if truth else None),
                            "prefix_messages": prefix,
                            "prefix_chars": sum(len(str(m.get("content") or "")) for m in prefix),
                        }
                    )
                    + "\n"
                )
                written += 1
                key = (r["rung"], off)
                per_cell[key] = per_cell.get(key, 0) + 1

    print(f"wrote {written} probes -> {args.out}")
    print(f"\nanchor={args.anchor}  per (state rung, offset):")
    sign = "-" if args.anchor == "edit" else "+"
    for rung in args.rungs:
        counts = [per_cell.get((rung, o), 0) for o in offsets]
        print(
            f"  {rung:8} "
            + "  ".join(f"{sign}{o}:{c:4d}" for o, c in zip(offsets, counts, strict=True))
            + f"   total {sum(counts)}"
        )
    print(f"\nskipped: {skipped}")


if __name__ == "__main__":
    main()
