"""IFEval converter (project map 7.5). Source: google/IFEval.

IFEval rows carry a prompt, a parallel ``instruction_id_list`` and ``kwargs``.
We translate each instruction into this harness's constraint format
(``{"type": "ifeval:<id>", **kwargs}``) for the constraints evaluator. Only a
focused subset of IFEval instruction types is implemented
(scoring.constraints.IFEVAL_SUPPORTED_INSTRUCTIONS); a row that uses ANY
unsupported instruction is SKIPPED whole (counted, never silently
partially-scored), because IFEval's metric requires every instruction in a
prompt to be checked.
"""

from __future__ import annotations

from typing import Any

from qeval.external.converters.base import ConverterSpec
from qeval.scoring.constraints import IFEVAL_SUPPORTED_INSTRUCTIONS


def map_row(raw: dict[str, Any]) -> dict[str, Any] | None:
    prompt = str(raw.get("prompt", "")).strip()
    instruction_ids = list(raw.get("instruction_id_list") or [])
    kwargs_list = list(raw.get("kwargs") or [])
    if not prompt or not instruction_ids or len(instruction_ids) != len(kwargs_list):
        return None
    if any(iid not in IFEVAL_SUPPORTED_INSTRUCTIONS for iid in instruction_ids):
        return None  # skipped: uses an instruction type this harness can't score yet

    constraints = []
    for iid, kw in zip(instruction_ids, kwargs_list, strict=True):
        params = {k: v for k, v in (kw or {}).items() if v is not None}
        constraints.append({"type": f"ifeval:{iid}", **params})

    return {
        "id": f"ifeval-{raw.get('key', '?')}",
        "benchmark_id": "ifeval",
        "messages": [{"role": "user", "content": prompt}],
        "expected": {"constraints": constraints},
        "metadata": {
            "instruction_id_list": instruction_ids,
            "source": "google/IFEval",
            "license": "Apache-2.0",
        },
    }


SPEC = ConverterSpec(
    benchmark_id="ifeval",
    hf_repo="google/IFEval",
    hf_config="default",
    hf_split="train",
    map_row=map_row,
    evaluator="constraints",
    license="Apache-2.0",
    notes=(
        "Instruction-following; only rows whose instruction types are all in "
        "IFEVAL_SUPPORTED_INSTRUCTIONS are converted (others skipped, counted)."
    ),
)
