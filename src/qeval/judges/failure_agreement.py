"""Agreement and calibration metrics for failure attribution: judge vs
itself (retest), judge vs a second judge, and judge vs the human sheet —
the AgentRx step metrics (exact, Acc@±k, mean distance) and the TRAIL
category / location / joint metrics.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from statistics import mean

from pydantic import BaseModel, ConfigDict

from qeval.judges.agreement import cohens_kappa
from qeval.judges.failure_attribution import CLASS_OF, LEAVES

Row = Mapping[str, str]


class StepAgreement(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    n: int
    exact: float
    acc1: float
    acc3: float
    acc5: float
    mean_abs: float


def _int(value: str | None) -> int | None:
    try:
        return int(value) if value not in (None, "", "unjudged", "None") else None
    except ValueError:
        return None


def step_agreement(pairs: Sequence[tuple[int, int]]) -> StepAgreement:
    if not pairs:
        return StepAgreement(n=0, exact=0.0, acc1=0.0, acc3=0.0, acc5=0.0, mean_abs=0.0)
    diffs = [abs(a - b) for a, b in pairs]
    n = len(diffs)
    return StepAgreement(
        n=n,
        exact=sum(d == 0 for d in diffs) / n,
        acc1=sum(d <= 1 for d in diffs) / n,
        acc3=sum(d <= 3 for d in diffs) / n,
        acc5=sum(d <= 5 for d in diffs) / n,
        mean_abs=mean(diffs),
    )


def _index(rows: Sequence[Row], condition: str | None) -> dict[str, Row]:
    return {
        r["pack_id"]: r
        for r in rows
        if condition is None or r.get("condition", "main") == condition
    }


class SheetComparison(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    n: int
    root_cause_kappa: float | None
    root_cause_agreement: float
    class_kappa: float | None
    class_agreement: float
    recoverable_kappa: float | None
    localization_kappa: float | None
    steps: StepAgreement
    position_mad: float


def compare_failure_sheets(
    rows_a: Sequence[Row],
    rows_b: Sequence[Row],
    *,
    condition_a: str = "main",
    condition_b: str = "retest",
    n_steps: Mapping[str, int] | None = None,
) -> SheetComparison:
    a, b = _index(rows_a, condition_a), _index(rows_b, condition_b)
    shared = [
        p
        for p in a
        if p in b and a[p]["root_cause"] != "unjudged" and b[p]["root_cause"] != "unjudged"
    ]
    leaves = [(a[p]["root_cause"], b[p]["root_cause"]) for p in shared]
    classes = [(CLASS_OF.get(x, x), CLASS_OF.get(y, y)) for x, y in leaves]
    recoverable = [(a[p]["recoverable_at_cut"], b[p]["recoverable_at_cut"]) for p in shared]
    localization = [(a[p]["localization_reached"], b[p]["localization_reached"]) for p in shared]
    steps = [
        (sa, sb)
        for p in shared
        for sa, sb in [(_int(a[p]["critical_step"]), _int(b[p]["critical_step"]))]
        if sa is not None and sb is not None
    ]
    mad = 0.0
    if n_steps and steps:
        fractions = [
            abs(sa - sb) / max(1, n_steps.get(p, 1) + 1)
            for p, (sa, sb) in zip(
                [
                    q
                    for q in shared
                    if _int(a[q]["critical_step"]) is not None
                    and _int(b[q]["critical_step"]) is not None
                ],
                steps,
                strict=True,
            )
        ]
        mad = mean(fractions)
    return SheetComparison(
        n=len(shared),
        root_cause_kappa=cohens_kappa(leaves) if leaves else None,
        root_cause_agreement=(sum(x == y for x, y in leaves) / len(leaves)) if leaves else 0.0,
        class_kappa=cohens_kappa(classes) if classes else None,
        class_agreement=(sum(x == y for x, y in classes) / len(classes)) if classes else 0.0,
        recoverable_kappa=cohens_kappa(recoverable) if recoverable else None,
        localization_kappa=cohens_kappa(localization) if localization else None,
        steps=step_agreement(steps),
        position_mad=mad,
    )


class CalibrationMetrics(BaseModel):
    """Judge vs human, the AgentRx and TRAIL metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    n: int
    steps: StepAgreement
    location_accuracy: float  # exact step
    leaf_macro_f1: float
    class_f1: float
    joint_accuracy: float  # leaf match AND exact step
    relaxed_joint_accuracy: float  # leaf match AND within ±1
    span_precision: float
    span_recall: float


def _macro_f1(pairs: Sequence[tuple[str, str]], labels: Sequence[str]) -> float:
    """pairs are (truth, prediction)."""
    f1s = []
    for label in labels:
        tp = sum(1 for t, p in pairs if t == label and p == label)
        fp = sum(1 for t, p in pairs if t != label and p == label)
        fn = sum(1 for t, p in pairs if t == label and p != label)
        if tp + fp + fn == 0:
            continue
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return mean(f1s) if f1s else 0.0


def _spans(row: Row) -> set[tuple[int, str]]:
    out: set[tuple[int, str]] = set()
    raw = row.get("secondary", "")
    for part in raw.split("|"):
        if not part.strip():
            continue
        bits = part.split(":")
        step = _int(bits[0])
        if step is not None and len(bits) >= 2:
            out.add((step, bits[1]))
    return out


def calibration_metrics(
    human_rows: Sequence[Row], judge_rows: Sequence[Row], *, judge_condition: str = "main"
) -> CalibrationMetrics:
    human = _index(human_rows, None)
    judge = _index(judge_rows, judge_condition)
    shared = [
        p
        for p in human
        if p in judge
        and human[p]["root_cause"] != "unjudged"
        and judge[p]["root_cause"] != "unjudged"
    ]
    leaves = [(human[p]["root_cause"], judge[p]["root_cause"]) for p in shared]
    classes = [(CLASS_OF.get(t, t), CLASS_OF.get(j, j)) for t, j in leaves]
    steps = []
    joint = 0
    relaxed = 0
    for p in shared:
        h, j = _int(human[p]["critical_step"]), _int(judge[p]["critical_step"])
        if h is None or j is None:
            continue
        steps.append((h, j))
        same_leaf = human[p]["root_cause"] == judge[p]["root_cause"]
        joint += same_leaf and h == j
        relaxed += same_leaf and abs(h - j) <= 1
    agreement = step_agreement(steps)
    tp = fp = fn = 0
    for p in shared:
        hs, js = _spans(human[p]), _spans(judge[p])

        def match(span: tuple[int, str], pool: set[tuple[int, str]]) -> bool:
            return any(abs(span[0] - s) <= 1 and span[1] == c for s, c in pool)

        tp += sum(1 for s in js if match(s, hs))
        fp += sum(1 for s in js if not match(s, hs))
        fn += sum(1 for s in hs if not match(s, js))
    n = len(steps)
    return CalibrationMetrics(
        n=len(shared),
        steps=agreement,
        location_accuracy=agreement.exact,
        leaf_macro_f1=_macro_f1(leaves, LEAVES),
        class_f1=_macro_f1(classes, ["capability", "process", "harness"]),
        joint_accuracy=(joint / n) if n else 0.0,
        relaxed_joint_accuracy=(relaxed / n) if n else 0.0,
        span_precision=(tp / (tp + fp)) if tp + fp else 0.0,
        span_recall=(tp / (tp + fn)) if tp + fn else 0.0,
    )


def render_sheet_comparison(c: SheetComparison, *, title: str) -> str:
    def k(v: float | None) -> str:
        return "—" if v is None else f"{v:.2f}"

    return "\n".join(
        [
            f"# {title}",
            "",
            f"Shared judged items: {c.n}.",
            "",
            "| field | agreement | kappa |",
            "|---|---|---|",
            f"| root_cause | {c.root_cause_agreement:.2f} | {k(c.root_cause_kappa)} |",
            f"| failure class | {c.class_agreement:.2f} | {k(c.class_kappa)} |",
            f"| recoverable_at_cut | — | {k(c.recoverable_kappa)} |",
            f"| localization_reached | — | {k(c.localization_kappa)} |",
            "",
            f"critical_step (n={c.steps.n}): exact {c.steps.exact:.2f}, Acc@±1 {c.steps.acc1:.2f}, "
            f"Acc@±3 {c.steps.acc3:.2f}, Acc@±5 {c.steps.acc5:.2f}, "
            f"mean |Δ| {c.steps.mean_abs:.2f} "
            f"steps, position MAD {c.position_mad:.3f}.",
            "",
        ]
    )


def render_calibration(m: CalibrationMetrics, *, title: str) -> str:
    return "\n".join(
        [
            f"# {title}",
            "",
            f"Items with both human and judge verdicts: {m.n}.",
            "",
            "AgentRx step metrics: "
            f"exact {m.steps.exact:.2f}, Acc@±1 {m.steps.acc1:.2f}, Acc@±3 {m.steps.acc3:.2f}, "
            f"Acc@±5 {m.steps.acc5:.2f}, mean distance {m.steps.mean_abs:.2f} steps.",
            "",
            "TRAIL metrics: "
            f"location accuracy {m.location_accuracy:.2f}, leaf macro-F1 {m.leaf_macro_f1:.2f}, "
            f"class F1 {m.class_f1:.2f}, joint accuracy {m.joint_accuracy:.2f}, relaxed joint (±1) "
            f"{m.relaxed_joint_accuracy:.2f}; secondary spans P {m.span_precision:.2f} / R "
            f"{m.span_recall:.2f}.",
            "",
        ]
    )


__all__ = [
    "CalibrationMetrics",
    "SheetComparison",
    "StepAgreement",
    "calibration_metrics",
    "compare_failure_sheets",
    "render_calibration",
    "render_sheet_comparison",
    "step_agreement",
]
