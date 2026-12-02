"""Score all Phase 2 discriminating probes with 50-instance cluster bootstrap.

Reads whichever Phase 2 JSONL outputs are present under ``reports/exp1_state_swap/``:
1. 2x2 factorial interaction: {BF16, IQ2_M} x {base, commit-nudge-v1}
2. Placebo & wording controls: IQ2_M base vs placebo (47 tok) vs v1 vs v2
3. llama.cpp engine parity: GGUF BF16 vs GGUF IQ2_M on stratified probes
4. Decision-boundary logit & entropy margins across BF16, Q4_K_M, IQ2_M
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))

from score_falsifier import tally as official_tally  # noqa: E402

from qeval.analysis.trajectory_features import load_instances  # noqa: E402


def boot_p(boots: list[float]) -> float:
    lo = sum(1 for b in boots if b <= 0.0) / len(boots)
    hi = sum(1 for b in boots if b >= 0.0) / len(boots)
    return min(1.0, 2.0 * min(lo, hi))


def load_arm(path: Path, instances: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    for ln in path.open(encoding="utf-8"):
        if not ln.strip():
            continue
        row = json.loads(ln)
        if row.get("error"):
            continue
        iid = row["instance_id"]
        t = official_tally(row, instances[iid].gold_files)
        t["instance_id"] = iid
        t["state_rung"] = row["state_rung"]
        ge = row.get("gold_edit_step")
        t["dist"] = None if ge is None else ge - row["probe_step"]
        out[row["probe_id"]] = t
    return out


def paired_inst_boot(
    ma: dict[str, dict[str, Any]],
    mb: dict[str, dict[str, Any]],
    pids: list[str],
    field: str = "gold_edit",
    iters: int = 4000,
) -> tuple[float, float, float, float, float, float, int]:
    by_i: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for pid in pids:
        by_i[ma[pid]["instance_id"]].append((ma[pid], mb[pid]))
    insts = sorted(by_i)

    def calc(sel: list[str]) -> tuple[float, float]:
        na = sum(x[0]["n"] for i in sel for x in by_i[i])
        nb = sum(x[1]["n"] for i in sel for x in by_i[i])
        return (
            sum(x[0][field] for i in sel for x in by_i[i]) / na,
            sum(x[1][field] for i in sel for x in by_i[i]) / nb,
        )

    ra, rb = calc(insts)
    rng = random.Random(0)
    boots = sorted(
        (lambda ab: ab[0] - ab[1])(calc([insts[rng.randrange(len(insts))] for _ in insts]))
        for _ in range(iters)
    )
    return (
        ra,
        rb,
        ra - rb,
        boots[int(0.025 * len(boots))],
        boots[int(0.975 * len(boots))],
        boot_p(boots),
        len(insts),
    )


def did_inst_boot(
    iq_nud: dict[str, dict[str, Any]],
    iq_base: dict[str, dict[str, Any]],
    bf_nud: dict[str, dict[str, Any]],
    bf_base: dict[str, dict[str, Any]],
    pids: list[str],
    field: str = "gold_edit",
    iters: int = 4000,
) -> tuple[float, float, float, float]:
    """Difference-in-differences: (IQ2_M_nudge - IQ2_M_base) - (BF16_nudge - BF16_base)."""
    by_i: dict[str, list[str]] = defaultdict(list)
    for pid in pids:
        by_i[iq_base[pid]["instance_id"]].append(pid)
    insts = sorted(by_i)

    def calc(sel: list[str]) -> float:
        ps = [p for i in sel for p in by_i[i]]

        def rate(m: dict[str, dict[str, Any]]) -> float:
            n = sum(m[p]["n"] for p in ps)
            return sum(m[p][field] for p in ps) / n

        return (rate(iq_nud) - rate(iq_base)) - (rate(bf_nud) - rate(bf_base))

    pt = calc(insts)
    rng = random.Random(1)
    boots = sorted(calc([insts[rng.randrange(len(insts))] for _ in insts]) for _ in range(iters))
    return pt, boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))], boot_p(boots)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=ROOT / "reports/exp1_state_swap")
    ap.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/exp1_state_swap/phase2_probes.md")
    args = ap.parse_args()

    instances = load_instances(args.datasets)
    d = args.dir
    bf_base = load_arm(d / "edit_responder_bf16.jsonl", instances)
    iq_base = load_arm(d / "edit_responder_iq2m.jsonl", instances)
    iq_nud = load_arm(d / "nudge_responder_iq2m.jsonl", instances)
    bf_nud = load_arm(d / "nudge_responder_bf16.jsonl", instances)
    iq_pl = load_arm(d / "placebo_responder_iq2m.jsonl", instances)
    iq_v2 = load_arm(d / "nudge_v2_responder_iq2m.jsonl", instances)
    lc_bf = load_arm(d / "llamacpp_parity_bf16.jsonl", instances)
    lc_iq = load_arm(d / "llamacpp_parity_iq2m.jsonl", instances)

    L: list[str] = ["# Phase 2: Discriminating Probes & Logit Mechanism\n"]
    w = L.append

    if bf_nud:
        shared = sorted(set(bf_base) & set(bf_nud) & set(iq_base) & set(iq_nud))
        w(
            f"## 1. 2x2 Factorial Interaction: {{BF16, IQ2_M}} x {{base, commit-nudge-v1}} "
            f"(n={len(shared)} probes)\n"
        )
        w("| contrast | inst | probes | A | B | delta [95% CI inst] | p (inst) |")
        w("| --- | --- | --- | --- | --- | --- | --- |")
        for label, ma, mb, sub in (
            ("BF16 nudge - BF16 base (pooled)", bf_nud, bf_base, shared),
            (
                "BF16 nudge - BF16 base (BF16 states)",
                bf_nud,
                bf_base,
                [p for p in shared if bf_base[p]["state_rung"] == "BF16"],
            ),
            (
                "BF16 nudge - BF16 base (IQ2_M states)",
                bf_nud,
                bf_base,
                [p for p in shared if bf_base[p]["state_rung"] == "IQ2_M"],
            ),
            ("IQ2_M nudge - IQ2_M base (pooled)", iq_nud, iq_base, shared),
            ("BF16 base - IQ2_M base (decision deficit)", bf_base, iq_base, shared),
            ("BF16 nudge - IQ2_M nudge", bf_nud, iq_nud, shared),
        ):
            ra, rb, dl, lo, hi, pv, ni = paired_inst_boot(ma, mb, sub)
            w(
                f"| {label} | {ni} | {len(sub)} | {ra:.4f} | {rb:.4f} | "
                f"{dl:+.4f} [{lo:+.4f}, {hi:+.4f}] | {pv:.4f} |"
            )
        did, lo, hi, pv = did_inst_boot(iq_nud, iq_base, bf_nud, bf_base, shared)
        w(
            f"\n**Interaction DiD `(IQ2_M_nudge - IQ2_M_base) - (BF16_nudge - BF16_base)`: "
            f"{did:+.4f} [{lo:+.4f}, {hi:+.4f}], p = {pv:.4f}**\n"
        )

    if iq_pl or iq_v2:
        w("\n## 2. Placebo (exact 47 tokens) & Second Wording (v2) Controls on IQ2_M\n")
        w("| contrast | inst | probes | A | B | delta [95% CI inst] | p (inst) |")
        w("| --- | --- | --- | --- | --- | --- | --- |")
        if iq_pl:
            sp = sorted(set(iq_pl) & set(iq_base) & set(iq_nud))
            for label, ma, mb in (
                ("Placebo (47 tok) - IQ2_M base", iq_pl, iq_base),
                ("Commit-nudge-v1 - Placebo (47 tok)", iq_nud, iq_pl),
            ):
                ra, rb, dl, lo, hi, pv, ni = paired_inst_boot(ma, mb, sp)
                w(
                    f"| {label} | {ni} | {len(sp)} | {ra:.4f} | {rb:.4f} | "
                    f"{dl:+.4f} [{lo:+.4f}, {hi:+.4f}] | {pv:.4f} |"
                )
        if iq_v2:
            sv = sorted(set(iq_v2) & set(iq_base) & set(iq_nud))
            for label, ma, mb in (
                ("Commit-nudge-v2 - IQ2_M base", iq_v2, iq_base),
                ("Commit-nudge-v2 - Commit-nudge-v1", iq_v2, iq_nud),
            ):
                ra, rb, dl, lo, hi, pv, ni = paired_inst_boot(ma, mb, sv)
                w(
                    f"| {label} | {ni} | {len(sv)} | {ra:.4f} | {rb:.4f} | "
                    f"{dl:+.4f} [{lo:+.4f}, {hi:+.4f}] | {pv:.4f} |"
                )

    if lc_iq and not lc_bf:
        sv = sorted(set(lc_iq) & set(iq_base) & set(bf_base))
        w(
            f"\n## 3. llama.cpp Engine Parity "
            f"(GGUF IQ2_M on llama.cpp vs vLLM, n={len(sv)} stratified probes)\n"
        )
        w("| contrast | inst | probes | A | B | delta [95% CI inst] | p (inst) |")
        w("| --- | --- | --- | --- | --- | --- | --- |")
        for lbl, ma, mb in (
            ("llama.cpp IQ2_M - vLLM IQ2_M (engine parity)", lc_iq, iq_base),
            ("vLLM BF16 - llama.cpp IQ2_M (deficit)", bf_base, lc_iq),
            ("vLLM BF16 - vLLM IQ2_M (same subset)", bf_base, iq_base),
        ):
            ra, rb, dl, lo, hi, pv, ni = paired_inst_boot(ma, mb, sv)
            w(
                f"| {lbl} | {ni} | {len(sv)} | {ra:.4f} | {rb:.4f} | "
                f"{dl:+.4f} [{lo:+.4f}, {hi:+.4f}] | {pv:.4f} |"
            )

    if lc_bf and lc_iq:
        sl = sorted(set(lc_bf) & set(lc_iq))
        w(
            f"\n## 3. llama.cpp Engine Parity "
            f"(GGUF BF16 vs GGUF IQ2_M, n={len(sl)} stratified probes)\n"
        )
        w("| engine / contrast | inst | probes | BF16 | IQ2_M | delta [95% CI inst] | p (inst) |")
        w("| --- | --- | --- | --- | --- | --- | --- |")
        ra, rb, dl, lo, hi, pv, ni = paired_inst_boot(lc_bf, lc_iq, sl)
        w(
            f"| llama.cpp (GGUF BF16 - GGUF IQ2_M) | {ni} | {len(sl)} | {ra:.4f} | {rb:.4f} | "
            f"{dl:+.4f} [{lo:+.4f}, {hi:+.4f}] | {pv:.4f} |"
        )
        sv = [p for p in sl if p in bf_base and p in iq_base]
        ra2, rb2, dl2, lo2, hi2, pv2, ni2 = paired_inst_boot(bf_base, iq_base, sv)
        w(
            f"| vLLM on same subset (BF16 - IQ2_M) | {ni2} | {len(sv)} | {ra2:.4f} | {rb2:.4f} | "
            f"{dl2:+.4f} [{lo2:+.4f}, {hi2:+.4f}] | {pv2:.4f} |"
        )

    logit_files = {
        name: d / f"decision_logits_{slug}.jsonl"
        for name, slug in (("BF16", "bf16"), ("Q4_K_M", "q4km"), ("IQ2_M", "iq2m"))
        if (d / f"decision_logits_{slug}.jsonl").exists()
    }
    if logit_files:
        w("\n## 4. Decision-Boundary Logit Masses & Entropy (top-20, echo=False)\n")
        loaded = {
            name: {
                json.loads(ln)["probe_id"]: json.loads(ln)
                for ln in p.open(encoding="utf-8")
                if ln.strip()
            }
            for name, p in logit_files.items()
        }
        common = sorted(set.intersection(*(set(m) for m in loaded.values())))
        n_inst_l = (
            len({next(iter(loaded.values()))[p]["instance_id"] for p in common}) if common else 0
        )
        w(f"Matched edit-vs-read pairs: **{len(common)}** across {n_inst_l} instances.\n")
        w(
            "| model | cond | H_think | H_cmd_neu | neu P(edit) | neu P(read) | "
            "neu log(E/R) | H_cmd_cond | cond P(edit) | cond P(read) | cond log(E/R) |"
        )
        w("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")

        def _vals(m: dict[str, Any], cond: str, boundary: str, metric: str) -> list[float]:
            out = []
            for pid in common:
                c = m[pid]["conditions"].get(cond)
                if not c:
                    continue
                v = (c.get(boundary) or {}).get(metric)
                if v is not None and not math.isnan(v):
                    out.append(float(v))
            return out

        cols = (
            ("think", "entropy"),
            ("cmd_neutral", "entropy"),
            ("cmd_neutral", "mass_edit"),
            ("cmd_neutral", "mass_read"),
            ("cmd_neutral", "log_ratio_edit_read"),
            ("cmd_cond", "entropy"),
            ("cmd_cond", "mass_edit"),
            ("cmd_cond", "mass_read"),
            ("cmd_cond", "log_ratio_edit_read"),
        )
        for name in ("BF16", "Q4_K_M", "IQ2_M"):
            if name not in loaded:
                continue
            for cond in ("base", "nudge"):
                vs = [
                    st.mean(_vals(loaded[name], cond, b, k))
                    if _vals(loaded[name], cond, b, k)
                    else float("nan")
                    for b, k in cols
                ]
                w(
                    f"| {name} | {cond} | {vs[0]:.3f} | {vs[1]:.3f} | {vs[2]:.4f} | {vs[3]:.4f} | "
                    f"{vs[4]:+.3f} | {vs[5]:.3f} | {vs[6]:.4f} | {vs[7]:.4f} | {vs[8]:+.3f} |"
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
