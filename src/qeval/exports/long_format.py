"""Per-example normalized long-format export (evaluation suite spec sections
3.4, 25). Reads directly from run directories — requests.jsonl (for
repetition_index), metrics.jsonl, and resolved_config.yaml (for condition
fields) — and never mutates them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from qeval.io import read_jsonl
from qeval.suites.matrix import condition_id, pairing_id, sampler_label


def subset_name(subset_ids_file: str | None) -> str | None:
    """The frozen subset a run was scored on, e.g. ``third_0``.

    Runs name subsets by path; the identity is the file's stem. `None` means
    the whole prepared benchmark, which is a different condition from any
    subset of it.
    """
    if not subset_ids_file:
        return None
    return Path(str(subset_ids_file)).stem


def _condition_fields(resolved_config: dict[str, Any]) -> dict[str, Any]:
    model = resolved_config.get("model", {})
    engine = resolved_config.get("engine", {})
    generation = resolved_config.get("generation", {})
    benchmark = resolved_config.get("benchmark", {})
    return {
        "model_revision": model.get("revision"),
        "weight_quant": model.get("quantization"),
        "engine": engine.get("manifest_id"),
        "kv_format": generation.get("kv_cache_precision"),
        "mtp_depth": generation.get("mtp_num_speculative_tokens") or 0,
        "benchmark": benchmark.get("id"),
        "context_length": generation.get("context_length"),
        "sampling_seed": generation.get("seed"),
        # Without these two a budgeted ladder cell and an unbudgeted probe on a
        # different subset share a condition_id, and pooling by condition mixes
        # them. That is not hypothetical — it happened on 2026-08-11.
        "reasoning_budget": generation.get("reasoning_budget_tokens"),
        "subset": subset_name(benchmark.get("subset_ids_file")),
        "sampler": sampler_label(generation),
        # Agent runs only; None everywhere else, which condition_id hashes
        # identically to the key being absent, so no single-shot id changes.
        "harness": resolved_config.get("harness"),
        "harness_profile": resolved_config.get("harness_profile"),
    }


def build_long_format_rows(run_dirs: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        config_path = run_dir / "resolved_config.yaml"
        if not config_path.exists():
            continue
        resolved_config = yaml.safe_load(config_path.read_text())
        condition_fields = _condition_fields(resolved_config)
        cid = condition_id(condition_fields)

        # The per-request seed, not the experiment's base seed: repetition k
        # draws with seed base+k, and `analyze variance` buckets by
        # sampling_seed. Reading it from the config would put every repetition
        # in one bucket and report no between-seed variance at all.
        requests_by_id = {r["request_id"]: r for r in read_jsonl(run_dir / "requests.jsonl")}
        for metric in read_jsonl(run_dir / "metrics.jsonl"):
            request = requests_by_id.get(metric["request_id"], {})
            repetition = request.get("repetition_index", 0)
            seed = request.get("seed", condition_fields["sampling_seed"])
            pid = pairing_id(
                {
                    "benchmark": condition_fields["benchmark"],
                    "example_id": metric["example_id"],
                    "repetition": repetition,
                    "prompt_version": None,
                    "sampling_seed": seed,
                }
            )
            rows.append(
                {
                    "run_id": metric["run_id"],
                    "run_dir": str(run_dir),
                    "request_id": metric["request_id"],
                    "example_id": metric["example_id"],
                    "repetition": repetition,
                    "metric": metric["metric"],
                    "value": metric["value"],
                    "unit": metric["unit"],
                    "evaluator": metric["evaluator"],
                    "condition_id": cid,
                    "pairing_id": pid,
                    **condition_fields,
                    # Overrides the condition's base seed deliberately: the
                    # condition is "seeded at 42", the row is "this draw used
                    # 43". condition_id keeps the base seed so repetitions stay
                    # one condition rather than splitting into N.
                    "sampling_seed": seed,
                }
            )
    return rows


def write_long_format(rows: list[dict[str, Any]], output_path: Path) -> None:
    if output_path.suffix == ".parquet":
        import polars as pl

        pl.DataFrame(rows).write_parquet(output_path)
    else:
        import orjson

        output_path.write_bytes(b"\n".join(orjson.dumps(r) for r in rows) + b"\n")
