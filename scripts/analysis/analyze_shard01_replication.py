"""Replicate the Commitment Gap on the 50 unseen shard_01 instances (600 trajectories).

Extracts mini-SWE-agent trajectories from the archived shard_01 exports under
``/mnt/dsc_capstone_shared/team3/exports/`` and scores them with the exact
committed ``qeval.analysis`` pipeline (``parse_steps``, ``extract_features``,
``segments_of``, ``km_rmst``). Reports per-seed and instance-cluster-bootstrapped
RMST delay and resolve contrasts across BF16, Q8_0, Q4_K_M, and IQ2_M.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics as st
import subprocess
import tarfile
from pathlib import Path

from qeval.analysis.failure_stage import FailureStage
from qeval.analysis.trajectory_features import TrajectoryFeatures, extract_features, load_instances
from qeval.analysis.trajectory_segments import SEGMENT_TAU, km_rmst, segments_of
from qeval.analysis.trajectory_steps import parse_steps

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPORTS = Path("/mnt/dsc_capstone_shared/team3/exports")
RUNGS = ("BF16", "Q8_0", "Q4_K_M", "IQ2_M")
SEEDS = (42, 43, 44)


def _export_sources(exports: Path) -> list[tuple[str, int, Path]]:
    return [
        ("BF16", 42, exports / "bf16-shard01-20261015T055400Z/seed42-llama-cpp.tar.zst"),
        ("BF16", 43, exports / "bf16-shard01-20261015T055400Z/seed43-vllm-tp4.tar.zst"),
        ("BF16", 44, exports / "bf16-shard01-20261015T055400Z/seed44-vllm-tp4.tar.zst"),
        ("Q8_0", 42, exports / "q8-shard01-20261016T022500Z/seed42-vllm-tp4.tar.zst"),
        ("Q8_0", 43, exports / "q8-shard01-20261016T022500Z/seed43-vllm-tp4.tar.zst"),
        ("Q8_0", 44, exports / "q8-shard01-20261016T022500Z/seed44-vllm-tp4.tar.zst"),
        ("Q4_K_M", 42, exports / "q4-shard01-20261022T071000Z/seed42-vllm-tp4.tar.zst"),
        ("Q4_K_M", 43, exports / "q4-shard01-20261022T071000Z/seed43-vllm-tp4.tar.zst"),
        ("Q4_K_M", 44, exports / "q4-shard01-20261022T071000Z/seed44-vllm-tp4.tar.zst"),
        ("IQ2_M", 42, exports / "q2-shard01-20261022T134735Z/seed42-vllm-tp4.tar.zst"),
        ("IQ2_M", 43, exports / "q2-shard01-20261022T134735Z/seed43-vllm-tp4.tar.zst"),
        ("IQ2_M", 44, exports / "q2-shard01-20261022T134735Z/seed44-vllm-tp4.tar.zst"),
    ]


def _summary_dirs(exports: Path) -> dict[str, Path]:
    return {
        "BF16": exports / "bf16-shard01-20261015T055400Z",
        "Q8_0": exports / "q8-shard01-20261016T022500Z",
        "Q4_K_M": exports / "q4-shard01-20261022T071000Z",
        "IQ2_M": exports / "q2-shard01-20261022T134735Z",
    }


def boot_p(boots: list[float]) -> float:
    lo = sum(1 for b in boots if b <= 0.0) / len(boots)
    hi = sum(1 for b in boots if b >= 0.0) / len(boots)
    return min(1.0, 2.0 * min(lo, hi))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exports", type=Path, default=DEFAULT_EXPORTS)
    ap.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "reports/shard01_replication/shard01_board.md",
    )
    ap.add_argument("--iters", type=int, default=4000)
    args = ap.parse_args()

    instances = load_instances(args.datasets)
    subset_path = args.datasets / "prepared/swe-bench-verified/subsets/shard_01.json"
    shard01_ids = sorted(json.loads(subset_path.read_text(encoding="utf-8"))["ids"])
    id_set = set(shard01_ids)

    # Load per-task resolve outcomes from summary/per_task CSVs
    resolved: dict[tuple[str, int, str], bool] = {}
    summary_rows: dict[tuple[str, int], dict[str, str]] = {}
    for rung, d in _summary_dirs(args.exports).items():
        with (d / "summary.csv").open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                summary_rows[(rung, int(row["seed"]))] = row
        with (d / "per_task.csv").open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                iid = row.get("instance_id") or row.get("task_id") or ""
                if iid not in id_set:
                    continue
                seed = int(row["seed"])
                status = (row.get("status") or row.get("outcome") or "").lower()
                passed_flag = row.get("passed") or row.get("resolved") or ""
                is_pass = str(passed_flag).lower() in ("true", "1", "yes") or status in (
                    "passed",
                    "resolved",
                )
                resolved[(rung, seed, iid)] = is_pass

    feats: dict[tuple[str, int, str], TrajectoryFeatures] = {}
    for rung, seed, tpath in _export_sources(args.exports):
        proc = subprocess.Popen(["zstd", "-dc", str(tpath)], stdout=subprocess.PIPE)
        assert proc.stdout is not None
        found: dict[str, dict] = {}
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
            for member in tf:
                if not member.isfile() or not member.name.endswith("/mini_swe_trajectory.json"):
                    continue
                if "interrupted_attempt" in member.name or "attempt-history" in member.name:
                    continue
                iid = next(
                    (
                        part[len("harness_artifacts_") :]
                        for part in member.name.split("/")
                        if part.startswith("harness_artifacts_")
                    ),
                    None,
                )
                if iid not in id_set:
                    continue
                ef = tf.extractfile(member)
                if ef is not None:
                    found[iid] = json.loads(ef.read())
        proc.wait()
        for iid, traj in found.items():
            steps = parse_steps(traj)
            feats[(rung, seed, iid)] = extract_features(
                steps,
                rung=rung,
                seed=seed,
                run_id=f"shard01-{rung}-{seed}",
                profile="shard01-export",
                exit_status="",
                result_row={"instance_id": iid},
                instance=instances[iid],
                patch_text="",
                report=None,
                failure_stage=(
                    FailureStage.RESOLVED
                    if resolved.get((rung, seed, iid), False)
                    else FailureStage.F2P_FAIL
                ),
                runaway_tokens=None,
                runaway_match=None,
            )

    L: list[str] = []
    w = L.append
    w("# Observational Replication: SWE-bench Verified shard_01 (50 unseen instances)\n")
    w(
        "600 trajectories (4 rungs x 3 seeds x 50 instances completely disjoint from shard_00) "
        "served via vLLM TP=4 (except BF16 seed 42 on llama.cpp), scored with the exact "
        "committed `qeval.analysis` trajectory classifier and Kaplan-Meier RMST (tau=50).\n"
    )

    w("## Resolve rate and commitment clock per (rung, seed)\n")
    w(
        "| rung | seed | engine | resolved (/50) | clocks | censored | never edited gold | "
        "explore (med) | delay RMST (tau=50) | n_steps (med) |"
    )
    w("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for rung in RUNGS:
        for seed in SEEDS:
            cell = [feats[(rung, seed, i)] for i in shard01_ids if (rung, seed, i) in feats]
            segs = [s for s in (segments_of(f) for f in cell) if s is not None]
            rmst = km_rmst([(s.duration, s.event) for s in segs], SEGMENT_TAU)
            cens = sum(1 for s in segs if not s.event)
            ne = sum(1 for f in cell if f.first_gold_edit_step is None)
            srow = summary_rows[(rung, seed)]
            eng = srow.get("engine", "vllm")
            passed = int(srow["passed"])
            w(
                f"| {rung} | {seed} | {eng} | {passed}/50 ({passed / 50:.1%}) | {len(segs)} | "
                f"{cens} | {ne} | {st.median([s.explore for s in segs]):.1f} | {rmst:.2f} | "
                f"{st.median([f.n_steps for f in cell]):.1f} |"
            )

    w("\n## Instance-clustered RMST delay contrasts (50 instances, 4000 bootstrap draws)\n")
    w("| contrast | seeds | ref RMST | cmp RMST | delta [95% CI] | p |")
    w("| --- | --- | --- | --- | --- | --- |")

    def rmst_boot(
        rung_a: str, rung_b: str, seeds: tuple[int, ...] = SEEDS
    ) -> tuple[float, float, float, float, float, float]:
        def calc(sel: list[str]) -> tuple[float, float]:
            pa, pb = [], []
            for iid in sel:
                for s in seeds:
                    for rr, dst in ((rung_a, pa), (rung_b, pb)):
                        f = feats.get((rr, s, iid))
                        if f is not None:
                            seg = segments_of(f)
                            if seg is not None:
                                dst.append((seg.duration, seg.event))
            return km_rmst(pa, SEGMENT_TAU), km_rmst(pb, SEGMENT_TAU)

        ra, rb = calc(shard01_ids)
        rng = random.Random(0)
        boots = sorted(
            (lambda ab: ab[0] - ab[1])(
                calc([shard01_ids[rng.randrange(len(shard01_ids))] for _ in shard01_ids])
            )
            for _ in range(args.iters)
        )
        return (
            rb,
            ra,
            ra - rb,
            boots[int(0.025 * len(boots))],
            boots[int(0.975 * len(boots))],
            boot_p(boots),
        )

    for cmp_r, ref_r, seeds, label in (
        ("Q8_0", "BF16", SEEDS, "42,43,44"),
        ("Q4_K_M", "BF16", SEEDS, "42,43,44"),
        ("IQ2_M", "BF16", SEEDS, "42,43,44"),
        ("IQ2_M", "BF16", (43, 44), "43,44 (vLLM-only)"),
        ("IQ2_M", "Q8_0", SEEDS, "42,43,44"),
        ("IQ2_M", "Q4_K_M", SEEDS, "42,43,44"),
    ):
        ref_v, cmp_v, d, lo, hi, pv = rmst_boot(cmp_r, ref_r, seeds)
        w(
            f"| {cmp_r} - {ref_r} | {label} | {ref_v:.2f} | {cmp_v:.2f} | "
            f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}] | {pv:.4f} |"
        )

    w("\n## Instance-clustered resolve rate contrasts (50 instances)\n")
    w("| contrast | ref % | cmp % | delta [95% CI] | p |")
    w("| --- | --- | --- | --- | --- |")

    def resolve_boot(cmp_r: str, ref_r: str) -> tuple[float, float, float, float, float, float]:
        per = {}
        for iid in shard01_ids:
            a = [int(resolved.get((cmp_r, s, iid), False)) for s in SEEDS]
            b = [int(resolved.get((ref_r, s, iid), False)) for s in SEEDS]
            per[iid] = (sum(a) / len(a), sum(b) / len(b))
        ra = sum(v[0] for v in per.values()) / len(per)
        rb = sum(v[1] for v in per.values()) / len(per)
        rng = random.Random(1)
        boots = sorted(
            sum(
                per[shard01_ids[rng.randrange(len(shard01_ids))]][0]
                - per[shard01_ids[rng.randrange(len(shard01_ids))]][1]
                for _ in range(1)
            )
            for _ in range(1)
        )
        # Paired instance bootstrap
        boots = sorted(
            sum(
                (lambda v: v[0] - v[1])(per[shard01_ids[rng.randrange(len(shard01_ids))]])
                for _ in shard01_ids
            )
            / len(shard01_ids)
            for _ in range(args.iters)
        )
        return (
            rb,
            ra,
            ra - rb,
            boots[int(0.025 * len(boots))],
            boots[int(0.975 * len(boots))],
            boot_p(boots),
        )

    for cmp_r, ref_r in (
        ("Q8_0", "BF16"),
        ("Q4_K_M", "BF16"),
        ("IQ2_M", "BF16"),
        ("IQ2_M", "Q8_0"),
    ):
        rb, ra, d, lo, hi, pv = resolve_boot(cmp_r, ref_r)
        w(
            f"| {cmp_r} - {ref_r} | {rb:.1%} | {ra:.1%} | "
            f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}] | {pv:.4f} |"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
