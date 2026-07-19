"""JSONSchemaBench converter (project map §11.1 / Section A structured output).
Source: epfl-dlab/JSONSchemaBench.

Each row carries a JSON Schema (the ``json_schema`` field, stored as a JSON
string). The task is generation-under-constraint: the model must emit a JSON
instance that validates against that schema. We store the parsed schema in
``expected["json_schema"]`` so the existing ``json_schema_validity`` evaluator
scores the model output — no new scoring code.

A row whose schema is absent, unparseable, or not a valid Draft-2020-12 schema
is skipped (counted), because the evaluator would (correctly) refuse to score
against an invalid schema and we must not write junk into the prepared set.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from qeval.external.converters.base import ConverterSpec

_PROMPT = (
    "Generate a single JSON value that strictly validates against the following "
    "JSON Schema. Respond with only the JSON value and nothing else.\n\n"
    "JSON Schema:\n{schema}"
)


def _load_schema(raw: dict[str, Any]) -> dict[str, Any] | None:
    schema = raw.get("json_schema", raw.get("schema"))
    if schema is None:
        return None
    if isinstance(schema, str):
        try:
            schema = json.loads(schema)
        except (json.JSONDecodeError, ValueError):
            return None
    if not isinstance(schema, dict):
        return None
    # Reject schemas that jsonschema itself would reject — otherwise the
    # evaluator returns value=None ("invalid_schema_in_expected") for the row.
    try:
        from jsonschema import Draft202012Validator

        Draft202012Validator.check_schema(schema)
    except Exception:  # noqa: BLE001 - any schema error means skip the row
        return None
    return schema


def map_row(raw: dict[str, Any]) -> dict[str, Any] | None:
    schema = _load_schema(raw)
    if schema is None:
        return None
    canonical = json.dumps(schema, ensure_ascii=False, sort_keys=True)
    raw_id = (
        raw.get("unique_id")
        or raw.get("id")
        or hashlib.sha256(canonical.encode()).hexdigest()[:12]
    )
    return {
        "id": f"jsonschema-bench-{raw_id}",
        "benchmark_id": "jsonschema-bench",
        "messages": [{"role": "user", "content": _PROMPT.format(schema=canonical)}],
        "expected": {"json_schema": schema},
        "metadata": {
            "source": "epfl-dlab/JSONSchemaBench",
            "schema_source": str(raw.get("source", "")),
            "license": "Apache-2.0",
        },
    }


SPEC = ConverterSpec(
    benchmark_id="jsonschema-bench",
    hf_repo="epfl-dlab/JSONSchemaBench",
    hf_config="default",
    hf_split="test",
    map_row=map_row,
    evaluator="json_schema_validity",
    license="Apache-2.0",
    notes=(
        "JSON-Schema-conformant generation. Rows with absent/unparseable/invalid "
        "schemas are skipped (counted). hf_config selects the subset (e.g. "
        "Github_easy, Kubernetes) — confirm the exact config/split at prepare time."
    ),
)
