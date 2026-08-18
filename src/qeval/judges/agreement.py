"""Per-code agreement between two judges' coding sheets.

With human annotation deferred (rubric amendments 08-16/17), agreement between
two *independent* judges is the closest available substitute for validation —
and per-code agreement is the honest form: it says which codes to trust, not
whether "the judge" is trustworthy overall. Expected shape: high agreement on
surface-structural codes (rumination, abandoned, answer_discipline), lower on
deep-verification codes (first_error_pos on 100k-token derivations); reporting
that gap is a methods finding, not a failure.

Rows are matched by pack_id, sides by column: the A/B assignment is a
deterministic function of the pack salt, so both judges coded the same trace
under the same letter. ``unjudged`` values are excluded from agreement and
counted separately — a judge that failed to answer is missing data, not a
disagreement.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

# Codes compared as categories (percent agreement + Cohen's kappa).
CATEGORICAL_CODES = [
    "plan_stated",
    "plan_followed",
    "first_error_kind",
    "correction_lands",
    "rumination",
    "abandoned",
    "answer_matches",
    "answer_discipline",
]
# Pair-level codes live once per row (no _a/_b suffix).
PAIR_CODES = ["better_calibrated", "stronger_reasoning"]
# Codes compared as numbers (mean absolute difference where both coded), plus
# categorical agreement on whether the code fired at all ("none" vs a value).
NUMERIC_CODES = ["first_error_pos", "repetition_onset", "self_correction"]

MISSING = "unjudged"


class CodeAgreement(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str
    n: int
    n_missing: int
    percent_agreement: float | None
    kappa: float | None
    # Numeric codes only: MAD over the items both judges coded with a value,
    # and how many such items there were.
    mean_abs_diff: float | None = None
    n_both_valued: int = 0


def cohens_kappa(pairs: Sequence[tuple[str, str]]) -> float | None:
    """Unweighted Cohen's kappa; None when expected agreement is 1 (a single
    label used by both judges carries no information about chance)."""
    if not pairs:
        return None
    n = len(pairs)
    observed = sum(1 for a, b in pairs if a == b) / n
    counts_a = Counter(a for a, _ in pairs)
    counts_b = Counter(b for _, b in pairs)
    expected = sum(counts_a[k] * counts_b.get(k, 0) for k in counts_a) / (n * n)
    if expected >= 1.0:
        return None
    return (observed - expected) / (1 - expected)


def _pairs_for(
    rows_a: dict[str, dict[str, str]],
    rows_b: dict[str, dict[str, str]],
    column: str,
) -> tuple[list[tuple[str, str]], int]:
    """(both-judged value pairs, missing count) for one CSV column."""
    pairs: list[tuple[str, str]] = []
    missing = 0
    for pack_id in sorted(set(rows_a) & set(rows_b)):
        value_a = rows_a[pack_id].get(column, MISSING)
        value_b = rows_b[pack_id].get(column, MISSING)
        if MISSING in (value_a, value_b):
            missing += 1
        else:
            pairs.append((value_a, value_b))
    return pairs, missing


def _categorical(
    rows_a: dict[str, dict[str, str]], rows_b: dict[str, dict[str, str]], column: str, code: str
) -> CodeAgreement:
    pairs, missing = _pairs_for(rows_a, rows_b, column)
    agree = sum(1 for a, b in pairs if a == b)
    return CodeAgreement(
        code=code,
        n=len(pairs),
        n_missing=missing,
        percent_agreement=(agree / len(pairs)) if pairs else None,
        kappa=cohens_kappa(pairs),
    )


def _numeric(
    rows_a: dict[str, dict[str, str]], rows_b: dict[str, dict[str, str]], column: str, code: str
) -> CodeAgreement:
    pairs, missing = _pairs_for(rows_a, rows_b, column)
    # Fired-at-all agreement: "none" vs any value is a categorical question.
    fired = [("v" if a != "none" else "none", "v" if b != "none" else "none") for a, b in pairs]
    agree = sum(1 for a, b in fired if a == b)
    valued = [(float(a), float(b)) for a, b in pairs if a != "none" and b != "none"]
    return CodeAgreement(
        code=code,
        n=len(pairs),
        n_missing=missing,
        percent_agreement=(agree / len(fired)) if fired else None,
        kappa=cohens_kappa(fired),
        mean_abs_diff=(sum(abs(a - b) for a, b in valued) / len(valued)) if valued else None,
        n_both_valued=len(valued),
    )


def compare_sheets(
    rows_a: Sequence[dict[str, str]],
    rows_b: Sequence[dict[str, str]],
    *,
    categorical_codes: Sequence[str] = CATEGORICAL_CODES,
    numeric_codes: Sequence[str] = NUMERIC_CODES,
    pair_codes: Sequence[str] = PAIR_CODES,
) -> list[CodeAgreement]:
    """Per-code agreement over the pack_ids both sheets contain.

    Trace-level codes pool the _a and _b sides — the unit of agreement is a
    coded trace, and both judges saw the same trace under the same letter.
    """
    index_a = {row["pack_id"]: row for row in rows_a}
    index_b = {row["pack_id"]: row for row in rows_b}

    def merge_sides(index: dict[str, dict[str, str]], code: str) -> dict[str, dict[str, str]]:
        # One synthetic row per coded trace side, under the uniform key `code`.
        return {
            f"{pack_id}:{suffix}": {code: row.get(f"{code}_{suffix}", MISSING)}
            for pack_id, row in index.items()
            for suffix in ("a", "b")
        }

    results: list[CodeAgreement] = []
    for code in categorical_codes:
        results.append(
            _categorical(merge_sides(index_a, code), merge_sides(index_b, code), code, code)
        )
    for code in numeric_codes:
        results.append(_numeric(merge_sides(index_a, code), merge_sides(index_b, code), code, code))
    for code in pair_codes:
        results.append(_categorical(index_a, index_b, code, code))
    return results


def render_agreement(
    results: Sequence[CodeAgreement], *, judge_a: str, judge_b: str, n_pairs: int
) -> str:
    lines = [
        "# Judge–judge agreement",
        "",
        f"`{judge_a}` vs `{judge_b}` over {n_pairs} shared pack pairs (trace-level "
        "codes count each coded side once). With human annotation deferred, "
        "per-code agreement between independent judges is the validation "
        "surrogate: it says which codes to trust. `unjudged` sides are excluded "
        "from agreement and counted as missing.",
        "",
        "| code | n | missing | agreement | kappa | MAD (n both valued) |",
        "|---|---|---|---|---|---|",
    ]
    for result in results:
        agreement = (
            f"{result.percent_agreement:.2f}" if result.percent_agreement is not None else "—"
        )
        kappa = f"{result.kappa:.2f}" if result.kappa is not None else "—"
        mad = (
            f"{result.mean_abs_diff:.3f} ({result.n_both_valued})"
            if result.mean_abs_diff is not None
            else "—"
        )
        lines.append(
            f"| {result.code} | {result.n} | {result.n_missing} | {agreement} | {kappa} | {mad} |"
        )
    lines += [
        "",
        "Kappa is unweighted Cohen's; '—' means undefined (no shared items, or a "
        "single label used throughout — perfect-but-uninformative). For numeric "
        "codes the categorical columns measure fired-at-all agreement and MAD "
        "measures placement among items both judges valued.",
        "",
    ]
    return "\n".join(lines)
