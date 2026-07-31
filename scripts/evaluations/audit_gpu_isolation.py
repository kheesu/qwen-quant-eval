#!/usr/bin/env python3
"""Audit a completed run for GPU interference — did another process share the
GPU, and was the GPU throttled? Either invalidates timing/throughput results.

Every run already samples ALL GPUs once per second into `telemetry.jsonl`
(memory.used, utilization, power, temperature, clocks, throttle reasons), so this
is a pure after-the-fact check — nothing extra needs to be enabled.

    uv run python scripts/evaluations/audit_gpu_isolation.py <run_dir> [--gpu N]

Without --gpu the GPU is taken from the run's recorded CUDA_VISIBLE_DEVICES
(environment.json); if that is absent (runs made before it was captured) the
busiest GPU in the samples is used and the guess is reported.

Method: our own footprint is the *median* memory the target GPU holds while the
engine is resident. A sample materially above that median means another process
was co-resident. Contamination is reported as a fraction of samples so a result
can be qualified or discarded, not silently trusted.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

# Memory a co-resident process must exceed to count as interference. Well above
# the ~2-60 MiB of driver/display noise, well below any real model.
FOREIGN_MIB_TOLERANCE = 512


def _samples(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "telemetry.jsonl"
    if not path.exists():
        raise SystemExit(f"no telemetry.jsonl in {run_dir}")
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            record = json.loads(line)
            if record.get("source") == "nvidia" and record.get("extra", {}).get("gpus"):
                out.append(record)
    if not out:
        raise SystemExit(f"no nvidia telemetry samples in {run_dir}")
    return out


def _recorded_gpu(run_dir: Path) -> int | None:
    env_path = run_dir / "environment.json"
    if not env_path.exists():
        return None
    env = json.loads(env_path.read_text()).get("environment_variables", {})
    raw = env.get("CUDA_VISIBLE_DEVICES")
    if not raw:
        return None
    first = raw.split(",")[0].strip()
    return int(first) if first.isdigit() else None


def audit_sentry(path: Path, gpus: list[int] | None) -> int:
    """Authoritative check: the sentry log records actual PIDs per GPU, so a
    foreign process is identified by name/PID rather than inferred from a memory
    delta (our own server's buffers also grow)."""
    foreign: dict[tuple[int, int, str], dict[str, Any]] = {}
    polls = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            record = json.loads(line)
            polls += 1
            for app in record.get("apps", []):
                gpu = app.get("gpu", -1)
                if gpus and gpu not in gpus:
                    continue
                name = str(app.get("name", ""))
                if "llama-server" in name:
                    continue  # ours
                key = (gpu, app.get("pid", -1), name)
                entry = foreign.setdefault(
                    key, {"polls": 0, "max_mib": 0, "first": record["timestamp"]}
                )
                entry["polls"] += 1
                entry["max_mib"] = max(entry["max_mib"], int(app.get("mib") or 0))
                entry["last"] = record["timestamp"]
    print(f"sentry log:  {path}  ({polls} polls)")
    if not foreign:
        print("CLEAN: no foreign compute process observed on the audited GPUs.")
        return 0
    print("WARNING: foreign processes were co-resident — timing/throughput is NOT clean")
    print("(accuracy is unaffected: sharing does not change which tokens are generated)\n")
    for (gpu, pid, name) in sorted(foreign):
        e = foreign[(gpu, pid, name)]
        pct = e["polls"] / polls * 100
        print(
            f"  gpu{gpu}  pid={pid:<8} peak {e['max_mib']:>6} MiB  "
            f"present in {e['polls']}/{polls} polls ({pct:.1f}%)  {name}"
        )
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, nargs="?")
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--tolerance-mib", type=int, default=FOREIGN_MIB_TOLERANCE)
    parser.add_argument(
        "--sentry",
        type=Path,
        default=None,
        help="Audit a gpu_sentry.sh log instead of a run's telemetry (authoritative).",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="With --sentry: restrict to these GPU indices, e.g. 0,1,2,3",
    )
    args = parser.parse_args()

    if args.sentry is not None:
        gpus = [int(x) for x in args.gpus.split(",")] if args.gpus else None
        return audit_sentry(args.sentry, gpus)
    if args.run_dir is None:
        parser.error("run_dir is required unless --sentry is given")

    samples = _samples(args.run_dir)
    gpu = args.gpu if args.gpu is not None else _recorded_gpu(args.run_dir)
    inferred = False
    if gpu is None:
        # Fall back to the GPU that did the most work across the run.
        totals: dict[int, float] = {}
        for record in samples:
            for g in record["extra"]["gpus"]:
                totals[int(g["index"])] = totals.get(int(g["index"]), 0.0) + float(
                    g.get("utilization.gpu") or 0
                )
        gpu = max(totals, key=lambda k: totals[k])
        inferred = True

    mem: list[int] = []
    util: list[int] = []
    throttle: set[str] = set()
    for record in samples:
        for g in record["extra"]["gpus"]:
            if int(g["index"]) != gpu:
                continue
            mem.append(int(g.get("memory.used") or 0))
            util.append(int(g.get("utilization.gpu") or 0))
            code = str(g.get("clocks_throttle_reasons.active") or "")
            if code:
                throttle.add(code)

    if not mem:
        raise SystemExit(f"GPU {gpu} never appears in telemetry for {args.run_dir}")

    baseline = statistics.median(mem)
    over = [m for m in mem if m > baseline + args.tolerance_mib]
    contaminated = len(over) / len(mem)

    note = " (inferred — CUDA_VISIBLE_DEVICES not recorded)" if inferred else ""
    print(f"run:        {args.run_dir.name}")
    print(f"gpu:        {gpu}{note}")
    print(f"samples:    {len(mem)}  (~{len(mem)} s of wall-clock)")
    print(f"own memory: median {baseline:.0f} MiB, min {min(mem)} MiB")
    print(f"peak memory:{max(mem)} MiB  (+{max(mem) - baseline:.0f} MiB over own median)")
    print(f"utilization: mean {statistics.mean(util):.1f}%  min {min(util)}%")
    print(f"throttle reason codes seen: {sorted(throttle) or ['none']}")
    print()
    if over:
        print(
            f"WARNING: {len(over)}/{len(mem)} samples ({contaminated:.1%}) show "
            f">{args.tolerance_mib} MiB above our own footprint — another process was "
            f"co-resident. Timing/throughput for this run is NOT clean."
        )
        return 1
    print(
        "CLEAN: no sample exceeded our own footprint by more than "
        f"{args.tolerance_mib} MiB — no co-resident process detected. "
        "Timing/throughput can be trusted (subject to the throttle codes above)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
