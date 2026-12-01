"""Phase 2.4: Teacher-forced decision-boundary logit & entropy probe.

On every near-commit probe (d <= 2) that has both a real BF16 gold-edit sample
and a real IQ2_M non-edit (read/search) sample, measures exact per-token logprobs
and top-20 Shannon entropy at two decision boundaries using vLLM /v1/completions
with ``echo=True, logprobs=20, max_tokens=1``:

1. **Deliberation boundary** (immediately after ``<think>\\n``):
   - Initial entropy H_think
   - First-16-token mean logprob margin: lp(T_edit) - lp(T_read)
2. **Action boundary** (immediately after ``<parameter=command>\\n``):
   - Neutral (empty-thought) action entropy H_cmd_neutral and first-8-token
     mean logprob margin: lp(a_edit) - lp(a_read)
   - Commit-thought-conditioned (BF16's T_edit) action entropy H_cmd_cond and
     first-8-token mean logprob margin: lp(a_edit | T_edit) - lp(a_read | T_edit)

Measured both without and with the commit nudge (``--nudge-file``) so we obtain
exact logit shifts (in nats) across BF16, Q4_K_M, and IQ2_M.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path("/mnt/dsc_capstone_shared/team3/models/qwen36-27b-bf16")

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


def with_nudge(messages: list[dict[str, Any]], nudge: str | None) -> list[dict[str, Any]]:
    if not nudge:
        return messages
    out = [dict(m) for m in messages]
    tail = out[-1]
    tail["content"] = f"{tail.get('content') or ''}\n\n{nudge}"
    return out


def split_thought(text: str) -> tuple[str, str]:
    """Split vLLM's stripped pre-action text into (think_body, thought_preamble)."""
    if "\n\n\nTHOUGHT:" in text:
        a, b = text.split("\n\n\nTHOUGHT:", 1)
        return a.strip(), "THOUGHT:" + b.strip()
    if "\n\nTHOUGHT:" in text:
        a, b = text.split("\n\nTHOUGHT:", 1)
        return a.strip(), "THOUGHT:" + b.strip()
    return text.strip(), ""


def top_entropy(top_lp: dict[str, float] | None) -> float:
    """Truncated Shannon entropy (nats) over top-K logprobs, renormalized."""
    if not top_lp:
        return float("nan")
    ps = [math.exp(v) for v in top_lp.values()]
    z = sum(ps)
    if z <= 0:
        return float("nan")
    return -sum((p / z) * math.log(max(p / z, 1e-30)) for p in ps)


def slice_continuation_metrics(
    lp_obj: dict[str, Any], prefix_char_len: int, k_tokens: int
) -> dict[str, Any]:
    """Extract first-token entropy, first-token lp, first-K mean lp, and full mean lp."""
    offsets = lp_obj.get("text_offset") or []
    lps = lp_obj.get("token_logprobs") or []
    tops = lp_obj.get("top_logprobs") or []
    # Find first token whose offset >= prefix_char_len
    start = None
    for idx, off in enumerate(offsets):
        if off >= prefix_char_len:
            start = idx
            break
    if start is None or start >= len(lps):
        return {
            "n_tok": 0,
            "first_lp": None,
            "first_h": None,
            "k_mean_lp": None,
            "full_mean_lp": None,
        }
    # Exclude the 1 generated token at the very end (echo=True + max_tokens=1)
    end = max(start, len(lps) - 1)
    cont_lps = [x for x in lps[start:end] if x is not None]
    if not cont_lps:
        return {
            "n_tok": 0,
            "first_lp": None,
            "first_h": None,
            "k_mean_lp": None,
            "full_mean_lp": None,
        }
    k_slice = cont_lps[:k_tokens]
    first_top = tops[start] if start < len(tops) else None
    return {
        "n_tok": len(cont_lps),
        "first_lp": cont_lps[0],
        "first_h": top_entropy(first_top),
        "k_mean_lp": sum(k_slice) / len(k_slice),
        "full_mean_lp": sum(cont_lps) / len(cont_lps),
    }


async def score_text(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    base: str,
    model: str,
    prefix: str,
    continuation: str,
    k_tokens: int,
) -> dict[str, Any]:
    prompt = prefix + continuation
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 1,
        "temperature": 0.0,
        "logprobs": 20,
        "echo": True,
    }
    async with sem:
        r = await client.post(f"{base}/v1/completions", json=payload, timeout=600)
        r.raise_for_status()
        body = r.json()
    lp_obj = body["choices"][0]["logprobs"]
    return slice_continuation_metrics(lp_obj, len(prefix), k_tokens)


def select_probe_pairs(
    probes_path: Path, bf16_path: Path, iq2m_path: Path, datasets_dir: Path
) -> list[dict[str, Any]]:
    from qeval.analysis.trajectory_features import _matches_gold, load_instances
    from qeval.analysis.trajectory_steps import ActionClass, classify_action, edit_targets

    instances = load_instances(datasets_dir)
    bf16 = {
        json.loads(ln)["probe_id"]: json.loads(ln)
        for ln in bf16_path.open(encoding="utf-8")
        if not json.loads(ln).get("error")
    }
    iq2m = {
        json.loads(ln)["probe_id"]: json.loads(ln)
        for ln in iq2m_path.open(encoding="utf-8")
        if not json.loads(ln).get("error")
    }
    probes = {
        json.loads(ln)["probe_id"]: json.loads(ln) for ln in probes_path.open(encoding="utf-8")
    }

    pairs: list[dict[str, Any]] = []
    for pid in sorted(set(bf16) & set(iq2m) & set(probes)):
        pr = probes[pid]
        ge = pr.get("gold_edit_step")
        if ge is None or (ge - pr["probe_step"]) > 2:
            continue
        gold = instances[pr["instance_id"]].gold_files

        # Pick shortest non-truncated BF16 gold-edit sample
        edit_cands = []
        for s in bf16[pid]["samples"]:
            cmds = [c for c in (s.get("commands") or []) if isinstance(c, str) and c.strip()]
            if not cmds or s.get("pre_action_chars", 0) > 2200:
                continue
            cmd = cmds[0]
            if classify_action(cmd) == ActionClass.EDIT and any(
                _matches_gold(t, gold) for t in edit_targets(cmd)
            ):
                edit_cands.append((len(s.get("text") or ""), s.get("text") or "", cmd))

        # Pick shortest non-truncated IQ2_M read/search sample
        read_cands = []
        for s in iq2m[pid]["samples"]:
            cmds = [c for c in (s.get("commands") or []) if isinstance(c, str) and c.strip()]
            if not cmds or s.get("pre_action_chars", 0) > 2200:
                continue
            cmd = cmds[0]
            if classify_action(cmd) in (ActionClass.READ, ActionClass.SEARCH):
                read_cands.append((len(s.get("text") or ""), s.get("text") or "", cmd))

        if not edit_cands or not read_cands:
            continue
        edit_cands.sort(key=lambda x: x[0])
        read_cands.sort(key=lambda x: x[0])
        _, t_edit, a_edit = edit_cands[0]
        _, t_read, a_read = read_cands[0]
        pairs.append(
            {
                "probe_id": pid,
                "instance_id": pr["instance_id"],
                "state_rung": pr["state_rung"],
                "dist": ge - pr["probe_step"],
                "prefix_messages": pr["prefix_messages"],
                "t_edit": t_edit,
                "a_edit": a_edit,
                "t_read": t_read,
                "a_read": a_read,
            }
        )
    return pairs


async def main_async(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    nudge = args.nudge_file.read_text(encoding="utf-8").strip() if args.nudge_file else None
    pairs = select_probe_pairs(args.probes, args.bf16_samples, args.iq2m_samples, args.datasets)
    if args.limit:
        pairs = pairs[: args.limit]

    done: set[str] = set()
    if args.out.exists():
        for ln in args.out.open(encoding="utf-8"):
            if ln.strip():
                done.add(json.loads(ln)["probe_id"])
    todo = [p for p in pairs if p["probe_id"] not in done]
    print(f"Logit probe [{args.label}]: {len(pairs)} pairs, {len(done)} done, todo {len(todo)}")
    if not todo:
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.monotonic()

    async def process_one(client: httpx.AsyncClient, item: dict[str, Any]) -> dict[str, Any]:
        t_ed_body, t_ed_pre = split_thought(item["t_edit"])
        t_rd_body, _ = split_thought(item["t_read"])
        # Render exact Qwen3.6 chat prompt ending with "<|im_start|>assistant\n<think>\n"
        res_out: dict[str, Any] = {
            "probe_id": item["probe_id"],
            "instance_id": item["instance_id"],
            "state_rung": item["state_rung"],
            "dist": item["dist"],
            "label": args.label,
            "conditions": {},
        }
        conds = [("base", None)]
        if nudge:
            conds.append(("nudge", nudge))
        for cname, ntext in conds:
            msgs = with_nudge(item["prefix_messages"], ntext)
            p_think = tok.apply_chat_template(
                msgs, tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True
            )
            # Boundary 1: deliberation opening (first 16 tokens of T_edit vs T_read)
            # Clip continuations to 180 chars (~40 tokens) so prefill stays tiny & exact
            m_t_edit = await score_text(
                client, sem, args.base, args.model, p_think, t_ed_body[:180], 16
            )
            m_t_read = await score_text(
                client, sem, args.base, args.model, p_think, t_rd_body[:180], 16
            )
            # Boundary 2a: neutral empty-thought -> command opening (first 8 tokens)
            p_cmd_neutral = (
                p_think + "\n</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\n"
            )
            m_a_edit_neu = await score_text(
                client, sem, args.base, args.model, p_cmd_neutral, item["a_edit"][:160], 8
            )
            m_a_read_neu = await score_text(
                client, sem, args.base, args.model, p_cmd_neutral, item["a_read"][:160], 8
            )
            # Boundary 2b: BF16's commit-ready thought -> command opening (first 8 tokens)
            pre_block = f"{t_ed_pre}\n\n" if t_ed_pre else ""
            p_cmd_cond = (
                p_think
                + t_ed_body
                + f"\n</think>\n\n{pre_block}<tool_call>\n<function=bash>\n<parameter=command>\n"
            )
            m_a_edit_cond = await score_text(
                client, sem, args.base, args.model, p_cmd_cond, item["a_edit"][:160], 8
            )
            m_a_read_cond = await score_text(
                client, sem, args.base, args.model, p_cmd_cond, item["a_read"][:160], 8
            )
            res_out["conditions"][cname] = {
                "think_edit": m_t_edit,
                "think_read": m_t_read,
                "cmd_neutral_edit": m_a_edit_neu,
                "cmd_neutral_read": m_a_read_neu,
                "cmd_cond_edit": m_a_edit_cond,
                "cmd_cond_read": m_a_read_cond,
            }
        return res_out

    completed = 0
    async with httpx.AsyncClient() as client:
        with args.out.open("a", encoding="utf-8") as fh:
            tasks = [process_one(client, item) for item in todo]
            for fut in asyncio.as_completed(tasks):
                row = await fut
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                completed += 1
                if completed % 10 == 0 or completed == len(todo):
                    el = time.monotonic() - t0
                    print(f"  {completed}/{len(todo)}  {el:.1f}s elapsed", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", required=True, help="Model/rung label (e.g. BF16, Q4_K_M, IQ2_M)")
    ap.add_argument(
        "--probes", type=Path, default=ROOT / "reports/exp1_state_swap/probes_edit.jsonl"
    )
    ap.add_argument(
        "--bf16-samples",
        type=Path,
        default=ROOT / "reports/exp1_state_swap/edit_responder_bf16.jsonl",
    )
    ap.add_argument(
        "--iq2m-samples",
        type=Path,
        default=ROOT / "reports/exp1_state_swap/edit_responder_iq2m.jsonl",
    )
    ap.add_argument(
        "--nudge-file",
        type=Path,
        default=ROOT / "reports/exp1_state_swap/nudge_commit.txt",
    )
    ap.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    ap.add_argument("--base", default="http://127.0.0.1:8283")
    ap.add_argument("--model", default="qwen3.6-27b")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
