"""Paired comparison export (evaluation suite spec sections 3.4, 24, 25):
pairs a reference condition (e.g. weight_quant=bf16) against every other
value of one comparison dimension, matched by ``pairing_id`` — so BF16 and a
quantized response to the *same* example/repetition are compared, never
mismatched across examples.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any


def build_paired_table(
    rows: list[dict[str, Any]], reference_condition_value: str, comparison_dimension: str
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        dim_value = row.get(comparison_dimension)
        if dim_value is None:
            continue
        key = (row["pairing_id"], row["metric"])
        grouped[key][dim_value] = row

    paired_rows = []
    for (pid, metric), by_dim_value in grouped.items():
        reference_row = by_dim_value.get(reference_condition_value)
        if reference_row is None:
            continue
        for dim_value, row in by_dim_value.items():
            if dim_value == reference_condition_value:
                continue
            ref_value = reference_row["value"]
            cmp_value = row["value"]
            delta = (
                (cmp_value - ref_value)
                if isinstance(ref_value, (int, float)) and isinstance(cmp_value, (int, float))
                else None
            )
            paired_rows.append(
                {
                    "pairing_id": pid,
                    "metric": metric,
                    "comparison_dimension": comparison_dimension,
                    "reference_condition_value": reference_condition_value,
                    "comparison_condition_value": dim_value,
                    "reference_value": ref_value,
                    "comparison_value": cmp_value,
                    "delta": delta,
                    "reference_run_id": reference_row["run_id"],
                    "comparison_run_id": row["run_id"],
                }
            )
    return paired_rows
