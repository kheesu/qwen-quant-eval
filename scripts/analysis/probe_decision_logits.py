"""Phase 2.4: Decision-boundary logit & entropy probe (echo=False, zero-OOM).

On every near-commit probe (d <= 2) that has both a real BF16 gold-edit sample
and a real IQ2_M non-edit (read/search) sample, queries vLLM ``/v1/completions``
with ``max_tokens=1, temperature=0.0, logprobs=20, echo=False`` at three exact
decision boundaries (both without and with ``--nudge-file``):

1. ``think``: immediately after ``<|im_start|>assistant\\n<think>\\n``
2. ``cmd_neutral``: immediately after empty ``</think>`` + ``<parameter=command>\\n``
3. ``cmd_cond``: immediately after BF16's commit-ready ``<think>`` + ``<parameter=command>\\n``

At each boundary, records exact top-20 truncated Shannon entropy (nats), top-1
probability, total probability mass on edit-opening vs. read/search-opening bash
tokens, and log-probability of the actual BF16 edit-opener vs. IQ2_M read-opener.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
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

EDIT_OPENERS = frozenset(
    {"python", "python3", "sed", "perl", "patch", "apply", "ed", "awk", "cat", "tee", "echo"}
)
READ_OPENERS = frozenset(
    {"nl", "grep", "rg", "ag", "head", "tail", "find", "ls", "git", "less", "more", "wc", "stat"}
)
TEST_OPENERS = frozenset({"pytest", "py", "tox", "unittest", "nosetests", "./tests", "django"})


def with_nudge(messages: list[dict[str, Any]], nudge: str | None) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        cm = dict(m)
        if cm.get("tool_calls"):
            new_tcs = []
            for tc in cm["tool_calls"]:
                ntc = dict(tc)
                if isinstance(ntc.get("function"), dict):
                    fn = dict(ntc["function"])
                    if isinstance(fn.get("arguments"), str):
                        try:
                            fn["arguments"] = json.loads(fn["arguments"])
                        except Exception:
                            fn["arguments"] = {"raw": fn["arguments"]}
                    ntc["function"] = fn
                new_tcs.append(ntc)
            cm["tool_calls"] = new_tcs
        out.append(cm)
    if nudge:
        out[-1]["content"] = f"{out[-1].get('content') or ''}\n\n{nudge}"
    return out


def split_thought(text: str) -> tuple[str, str]:
    if "\n\n\nTHOUGHT:" in text:
        a, b = text.split("\n\n\nTHOUGHT:", 1)
        return a.strip(), "THOUGHT:" + b.strip()
    if "\n\nTHOUGHT:" in text:
        a, b = text.split("\n\nTHOUGHT:", 1)
        return a.strip(), "THOUGHT:" + b.strip()
    return text.strip(), ""


def _norm_tok(tok: str) -> str:
    return re.sub(r"[^a-z0-9_./-]", "", tok.strip().lower())


def summarize_top_logprobs(
    top_lp: dict[str, float] | None, edit_cmd: str, read_cmd: str
) -> dict[str, Any]:
    if not top_lp:
        return {
            "entropy": None,
            "top1_p": None,
            "mass_edit": None,
            "mass_read": None,
            "mass_test": None,
            "log_ratio_edit_read": None,
            "edit_opener_lp": None,
            "read_opener_lp": None,
            "top5": [],
        }
    items = sorted(top_lp.items(), key=lambda kv: -kv[1])
    ps = [math.exp(v) for _, v in items]
    z = sum(ps)
    ent = -sum((p / z) * math.log(max(p / z, 1e-30)) for p in ps) if z > 0 else float("nan")
    m_edit = sum(math.exp(v) for k, v in items if _norm_tok(k) in EDIT_OPENERS)
    m_read = sum(math.exp(v) for k, v in items if _norm_tok(k) in READ_OPENERS)
    m_test = sum(math.exp(v) for k, v in items if _norm_tok(k) in TEST_OPENERS)
    lr = math.log((m_edit + 1e-6) / (m_read + 1e-6))

    # Match actual command opening word (first whitespace-delimited token)
    ed_head = _norm_tok(edit_cmd.lstrip().split()[0]) if edit_cmd.strip() else ""
    rd_head = _norm_tok(read_cmd.lstrip().split()[0]) if read_cmd.strip() else ""
    ed_lp = next(
        (v for k, v in items if ed_head and ed_head.startswith(_norm_tok(k)) and _norm_tok(k)), None
    )
    rd_lp = next(
        (v for k, v in items if rd_head and rd_head.startswith(_norm_tok(k)) and _norm_tok(k)), None
    )

    return {
        "entropy": round(ent, 5),
        "top1_p": round(ps[0], 5),
        "top20_mass": round(z, 5),
        "mass_edit": round(m_edit, 6),
        "mass_read": round(m_read, 6),
        "mass_test": round(m_test, 6),
        "log_ratio_edit_read": round(lr, 5),
        "edit_opener_lp": round(ed_lp, 5) if ed_lp is not None else None,
        "read_opener_lp": round(rd_lp, 5) if rd_lp is not None else None,
        "top5": [(k, round(v, 4)) for k, v in items[:5]],
    }


async def probe_boundary(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    base: str,
    model: str,
    prompt: str,
    edit_cmd: str,
    read_cmd: str,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 1,
        "temperature": 0.0,
        "logprobs": 20,
        "echo": False,
    }
    r = await client.post(f"{base}/v1/completions", json=payload, timeout=600)
    r.raise_for_status()
    body = r.json()
    tops = (body["choices"][0].get("logprobs") or {}).get("top_logprobs") or []
    top0 = tops[0] if tops else None
    return summarize_top_logprobs(top0, edit_cmd, read_cmd)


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
        async with sem:
            return await _process_one_inner(client, item)

    async def _process_one_inner(client: httpx.AsyncClient, item: dict[str, Any]) -> dict[str, Any]:
        t_ed_body, t_ed_pre = split_thought(item["t_edit"])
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
            p_cmd_neutral = (
                p_think + "\n</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\n"
            )
            pre_block = f"{t_ed_pre}\n\n" if t_ed_pre else ""
            p_cmd_cond = (
                p_think
                + t_ed_body
                + f"\n</think>\n\n{pre_block}<tool_call>\n<function=bash>\n<parameter=command>\n"
            )
            m_think = await probe_boundary(
                client, sem, args.base, args.model, p_think, item["a_edit"], item["a_read"]
            )
            m_neu = await probe_boundary(
                client, sem, args.base, args.model, p_cmd_neutral, item["a_edit"], item["a_read"]
            )
            m_cond = await probe_boundary(
                client, sem, args.base, args.model, p_cmd_cond, item["a_edit"], item["a_read"]
            )
            res_out["conditions"][cname] = {
                "think": m_think,
                "cmd_neutral": m_neu,
                "cmd_cond": m_cond,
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
    ap.add_argument("--label", required=True)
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
