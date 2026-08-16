#!/usr/bin/env python3
"""Regenerate every paper artifact from the runs on disk, in one command.

    uv run python scripts/evaluations/paper_pack.py

Writes to reports/:
  code_ladder.md, bfcl_ladder.md, reasoning_length.md   (the tables)
  methods_appendix.md                                    (extracted, not transcribed)
  paper_manifest.json                                    (run_ids behind every cell)
  figures/*.png + *.pdf                                  (the three paper figures)

Every number the paper cites should regenerate from here; a number that does
not is a number with no anchor. Selection is by condition throughout (the
specs live in qeval.analysis.paper_pack), so re-running after new campaigns
land picks up exactly the cells that match — and the manifest records which
runs those were. The agent ladder appears in the manifest as discovered
conditions until its spec is pinned after the BF16 pilot.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

# Sibling table scripts: importable because `python scripts/evaluations/...`
# puts this directory on sys.path.
import agent_ladder_table
import bfcl_ladder_table
import code_ladder_table
import reasoning_length_table

from qeval.analysis.figures import render_paper_figures
from qeval.analysis.paper_pack import (
    ALL_SPECS,
    REFERENCE_RUNG,
    RUNGS,
    TRACE_JUDGE,
    TRACE_PACK_BENCHMARK,
    TRACE_SECOND_RATER,
    TRACE_TARGET_COMPARISON,
    build_manifest,
    render_methods_appendix,
)
from qeval.analysis.trace_pairs import build_pairs
from qeval.judges.trace_pack import (
    judge_pairs,
    load_raw_contents,
    render_exemplars,
    render_judge_report,
    select_exemplars,
)


def write_trace_section(runs_root: Path, out: Path) -> dict[str, object] | None:
    """trace_mechanism.md + trace_exemplars.md, replayed from the committed
    judge raw log — the pack rebuilds deterministically from the runs, the
    verdicts come only from the log (no HTTP here), so these artifacts are as
    regenerable as the raw log is durable. Returns the manifest entry."""
    import hashlib

    raw_log = out / "trace_pairs" / TRACE_PACK_BENCHMARK / f"judge_raw.{TRACE_JUDGE}.jsonl"
    if not raw_log.exists():
        print(f"  note: trace mechanism skipped — no judge raw log at {raw_log}")
        return None
    spec = next(s for s in ALL_SPECS if s.benchmark_id == TRACE_PACK_BENCHMARK)
    run_dirs = sorted(p for p in runs_root.iterdir() if p.is_dir())
    pairs = []
    for rung in [r for r in RUNGS if r != REFERENCE_RUNG]:
        built, _ = build_pairs(run_dirs, spec, reference_rung=REFERENCE_RUNG, comparison_rung=rung)
        pairs.extend(built)
    contents = load_raw_contents(raw_log)
    # Clip widths are the driver's defaults; the offline lookup never reads
    # the prompts, so they exist only to satisfy the shared assembly.
    _, judged = judge_pairs(
        pairs,
        lambda call_id, _prompt: contents.get(call_id),
        trace_chars=24000,
        pair_chars=16000,
        annotator=f"judge:{TRACE_JUDGE}",
        date="raw-log-replay",
    )
    report = render_judge_report(
        judged,
        target_comparison=TRACE_TARGET_COMPARISON,
        judge_identity=f"judge:{TRACE_JUDGE} (replayed from {raw_log.name})",
        judge_note=(
            "The judge is an independent API model — not a rung of this ladder. "
            f"Second rater: {TRACE_SECOND_RATER}; see the agreement report next "
            "to the raw logs."
        ),
    )
    (out / "trace_mechanism.md").write_text(report)
    print(f"wrote {out / 'trace_mechanism.md'}")
    exemplars = select_exemplars(pairs, judged, target_comparison=TRACE_TARGET_COMPARISON)
    (out / "trace_exemplars.md").write_text(render_exemplars(exemplars, judged))
    print(f"wrote {out / 'trace_exemplars.md'} ({len(exemplars)} exemplars)")
    return {
        "benchmark": TRACE_PACK_BENCHMARK,
        "judge": TRACE_JUDGE,
        "second_rater": TRACE_SECOND_RATER,
        "target_comparison": TRACE_TARGET_COMPARISON,
        "n_pairs": len(judged),
        "exemplar_pack_ids": [e.pack_id for e in exemplars],
        "raw_log_sha256": hashlib.sha256(raw_log.read_bytes()).hexdigest(),
    }


def _git_commit() -> str | None:
    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
            ).stdout.strip()
            or None
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    parser.add_argument("--skip-figures", action="store_true", help="tables/manifest/appendix only")
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    (out / "code_ladder.md").write_text(code_ladder_table.build_report(args.runs, args.datasets))
    print(f"wrote {out / 'code_ladder.md'}")
    (out / "bfcl_ladder.md").write_text(bfcl_ladder_table.build_report(args.runs, args.datasets))
    print(f"wrote {out / 'bfcl_ladder.md'}")
    (out / "reasoning_length.md").write_text(reasoning_length_table.build_report(args.runs))
    print(f"wrote {out / 'reasoning_length.md'}")
    (out / "agent_ladder.md").write_text(agent_ladder_table.build_report(args.runs))
    print(f"wrote {out / 'agent_ladder.md'}")

    (out / "methods_appendix.md").write_text(render_methods_appendix(args.runs, args.datasets))
    print(f"wrote {out / 'methods_appendix.md'}")

    trace_entry = write_trace_section(args.runs, out)

    manifest = {"git_commit": _git_commit(), **build_manifest(args.runs, args.datasets)}
    manifest["trace_pack"] = trace_entry or "no judge raw log on disk — run judge_trace_pack.py"
    (out / "paper_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out / 'paper_manifest.json'}")

    # Coverage: an empty cell in a table reads as "not run"; say it out loud
    # here too so a truncated board is never mistaken for a complete one.
    for benchmark_id, table in manifest["tables"].items():
        empty = [rung for rung, cell in table["rungs"].items() if not cell["run_ids"]]
        if empty:
            print(f"  note: {benchmark_id} has no cells for: {', '.join(empty)}")
    agent = manifest["agent_ladder"]
    if isinstance(agent, str):
        print(f"  note: agent ladder — {agent}")
    else:
        print(f"  agent ladder: {len(agent)} condition group(s) discovered")

    if not args.skip_figures:
        for path in render_paper_figures(args.runs, args.datasets, out / "figures"):
            print(f"wrote {path} (+ .pdf)")


if __name__ == "__main__":
    main()
