#!/usr/bin/env python3
"""Write the blinded trace-annotation pack for one benchmark's ladder.

For every comparison rung: all discordant pairs against the reference, plus a
seeded sample of concordant controls, rendered as blinded `pair_<id>.md` files
(Trace A / Trace B, identity withheld). The unblinding key — rung, outcome and
mechanical features per side — is written separately and must not be opened
until coding against notes/trace_rubric.md is finished.

Cells are selected by condition via the specs in qeval.analysis.paper_pack, so
the pairs here are exactly the items the published McNemar counts.

    uv run python scripts/evaluations/trace_annotation_pack.py
    uv run python scripts/evaluations/trace_annotation_pack.py --benchmark mbpp-plus
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from qeval.analysis.paper_pack import ALL_SPECS, REFERENCE_RUNG, RUNGS
from qeval.analysis.trace_pairs import (
    DEFAULT_SALT,
    TracePair,
    build_pairs,
    pack_key,
    render_pair_markdown,
)


def _summary(
    all_pairs: dict[str, list[TracePair]], all_counts: dict[str, dict[str, int]], salt: str
) -> str:
    lines = [
        "# Trace annotation pack — base rates",
        "",
        "Category counts are the FULL populations each comparison was drawn from; "
        "the pack contains every discordant pair and a seeded sample of concordant "
        "controls. Any excerpt quoted from this pack must be quoted against these "
        f"denominators. Sampling salt: `{salt}`.",
        "",
        "| Comparison | only ref | only cmp | both pass | both fail | pack pairs | missing |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, counts in all_counts.items():
        pairs = all_pairs[label]
        lines.append(
            f"| {label} | {counts['only_reference']} | {counts['only_comparison']} | "
            f"{counts['both_pass']} | {counts['both_fail']} | {len(pairs)} | "
            f"{counts['missing_traces']} |"
        )
    lines += [
        "",
        "## Reasoning length within the pack (median completion tokens)",
        "",
        "Descriptive, for the unblinded reader; the annotation files carry no token counts.",
        "",
        "| Comparison | reference | comparison |",
        "|---|---|---|",
    ]
    for label, pairs in all_pairs.items():
        ref = [p.reference.completion_tokens for p in pairs if p.reference.completion_tokens]
        cmp_ = [p.comparison.completion_tokens for p in pairs if p.comparison.completion_tokens]
        lines.append(
            f"| {label} | {median(ref):.0f} | {median(cmp_):.0f} |"
            if ref and cmp_
            else f"| {label} | — | — |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default="livecodebench")
    parser.add_argument("--reference", default=REFERENCE_RUNG)
    parser.add_argument(
        "--comparison",
        action="append",
        help="rung to compare against the reference (repeatable; default: all others)",
    )
    parser.add_argument("--controls", type=int, default=6, help="controls per concordant category")
    parser.add_argument(
        "--max-chars",
        type=int,
        default=0,
        help="clip each channel to this many chars with an elision marker (0 = full text)",
    )
    parser.add_argument("--salt", default=DEFAULT_SALT)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("reports/trace_pairs"))
    args = parser.parse_args()

    spec = next((s for s in ALL_SPECS if s.benchmark_id == args.benchmark), None)
    if spec is None:
        raise SystemExit(
            f"no condition spec for {args.benchmark!r}; known: "
            f"{[s.benchmark_id for s in ALL_SPECS]}"
        )
    comparisons = args.comparison or [r for r in RUNGS if r != args.reference]
    run_dirs = sorted(p for p in args.runs.iterdir() if p.is_dir())

    out_dir = args.output / spec.benchmark_id
    pairs_dir = out_dir / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)

    all_pairs: dict[str, list[TracePair]] = {}
    all_counts: dict[str, dict[str, int]] = {}
    key: dict[str, object] = {}
    for rung in comparisons:
        label = f"{args.reference}-vs-{rung}"
        pairs, counts = build_pairs(
            run_dirs,
            spec,
            reference_rung=args.reference,
            comparison_rung=rung,
            controls_per_category=args.controls,
            salt=args.salt,
        )
        all_pairs[label], all_counts[label] = pairs, counts
        key.update(pack_key(pairs))
        for pair in pairs:
            path = pairs_dir / f"pair_{pair.pack_id}.md"
            path.write_text(render_pair_markdown(pair, max_chars=args.max_chars or None))
        print(f"{label}: {len(pairs)} pairs ({counts})")

    (out_dir / "UNBLIND_KEY.json").write_text(json.dumps(key, indent=2, sort_keys=True))
    (out_dir / "summary.md").write_text(_summary(all_pairs, all_counts, args.salt))
    print(f"\nwrote {sum(len(p) for p in all_pairs.values())} blinded pairs to {pairs_dir}")
    print(f"base rates: {out_dir / 'summary.md'}")
    print("UNBLIND_KEY.json written — do not open until coding is done")


if __name__ == "__main__":
    main()
