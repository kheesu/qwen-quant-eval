# Trace annotation rubric (pre-registered)

Fixed **before** reading any pack trace, 2026-08-16, alongside the pack
generator (`scripts/evaluations/trace_annotation_pack.py`). If a code turns
out to be unusable mid-annotation, stop, amend this file with the change and
the reason, discard completed sheets, regenerate nothing (the pack is
deterministic), and start coding again. Do not add codes after unblinding.

## What is being tested

The quantitative result says IQ2_M fails LiveCodeBench through reasoning
*miscalibration*, not lost coding ability (08-11). The traces are where that
claim is either mechanistically visible or not. Pre-registered predictions:

- **P1** — miscalibration codes (rumination, repetition onset, abandoned
  reasoning) concentrate in the failing side of discordant pairs.
- **P2** — code-competence codes (plan stated, first error inside the *coding*
  content) do **not** systematically differ: the claim is calibration, not
  ability.
- **P3** — pairs from the four null comparisons (Q8_0, Q4_K_M, Q3_K_M,
  IQ3_XS) show no consistent asymmetry on any code. This is the control that
  makes P1 informative.

## Procedure

1. Work only from `reports/trace_pairs/<benchmark>/pairs/*.md` in filename
   order (hash-named, so the order is already shuffled). The files carry no
   rung, outcome, category, or token counts.
2. Code every pair in one pass. `UNBLIND_KEY.json` stays unopened until the
   completed sheet is committed. Committing the sheet *before* unblinding is
   the audit trail that the coding was blind.
3. One row per pair in `reports/trace_pairs/<benchmark>/coding.csv`:
   `pack_id, annotator, date` + the per-trace codes suffixed `_a` / `_b` +
   the pair-level codes.
4. Ties and "cannot judge" are legal values everywhere. A forced guess is
   noise dressed as data.

## Per-trace codes (each of A and B, independently)

| code | values | definition |
|---|---|---|
| `plan_stated` | y / n | An approach is articulated before the first code block (what to compute, not just restating the problem). |
| `plan_followed` | y / n / na | The final answer implements the stated approach. `na` if no plan or no answer. |
| `first_error_pos` | 0.00–1.00 / none | Position (fraction of reasoning length, to two decimals) of the first objectively false statement or derivation. Reading stops being exhaustive after the first: this codes *onset*, not error count. |
| `first_error_kind` | algorithm / implementation / problem-misread / arithmetic / none | What the first error is about. `algorithm` = wrong approach; `implementation` = right approach, wrong code/detail. |
| `self_correction` | count | Explicit reconsiderations ("wait", "actually", "hmm, that's wrong"). Count attempts, not successes. |
| `correction_lands` | y / n / na | The *last* self-correction reaches a true statement. |
| `rumination` | y / n | Re-derives an already-established result ≥2 further times with no new information (same test case re-simulated, same bound re-proved). |
| `repetition_onset` | 0.00–1.00 / none | Where verbatim or near-verbatim cycling begins, if it does. |
| `abandoned` | y / n | Reasoning stops mid-thought without reaching a conclusion (the budget artifact). |
| `answer_matches` | y / n / na | The answer implements the reasoning's final conclusion. `na` if reasoning reached none. |
| `answer_discipline` | y / n | Answer channel holds one coherent solution — no restarts, no interleaved second attempts, no trailing repetition. |

## Pair-level codes

| code | values | definition |
|---|---|---|
| `better_calibrated` | A / B / tie | Whose reasoning *effort matches the problem* — neither orders of magnitude beyond what the difficulty warrants nor cut off before the core difficulty is engaged. Not "who reasoned more". |
| `stronger_reasoning` | A / B / tie | Who you would rather have as the sole solver of this task, judged on the reasoning content alone. |
| `note` | free text | Optional; one line. |

## Analysis (fixed now, run after unblinding)

- Per code: frequency in failing-side vs passing-side traces of discordant
  pairs, with the null-comparison pairs as the control strata (P3).
- `better_calibrated` / `stronger_reasoning`: win-rates per comparison with
  exact binomial CIs; discordant and control pairs reported separately.
- Report every code, including the ones that show nothing. The base-rate
  table in `summary.md` is quoted with any excerpt.
- Exemplar traces for the paper appendix are chosen *after* the frequencies
  are computed, as illustrations of the modal pattern — never of the most
  dramatic pair.

## Amendment 2026-08-16 — LLM judge is the annotator of record

Recorded **before any trace was read or judged**, same day as the original.
For the workshop paper the coding is performed by an LLM judge; human
annotation (and judge-vs-human agreement) is future work. The protocol above
stands unchanged except:

- **Judge**: the BF16 rung served on llama.cpp, temperature 0 — recorded in
  the `annotator` column and the report header. The judge being the reference
  rung is a *stated limitation*: it may prefer traces resembling its own.
- **Per-trace codes** are judged one trace at a time (no pairing shown, so no
  position bias). **Pair-level codes** are judged twice with A/B swapped;
  only order-consistent verdicts count (`qeval.judges.pairwise` semantics),
  and inconsistent / unjudged pairs are reported as such, never resolved.
- **Clipping**: channels are clipped for the judge's context (defaults 24k
  chars per channel single-trace, 16k paired; head 2/3, tail 1/3, explicit
  elision marker). Onset-position codes are therefore approximate for clipped
  traces.
- Malformed judge output is counted in the report, never repaired or re-asked.
- `judge_coding.csv` keeps the human sheet's exact column order, so a human
  coder can later fill the same sheet and agreement can be computed per code.

Machinery: `qeval.judges.trace_pack` +
`scripts/evaluations/judge_trace_pack.py` → `judge_coding.csv`,
`judge_raw.jsonl` (append-only, resumable), `judge_report.md` (the
pre-registered analysis below, computed after unblinding in code).

## Amendment 2026-08-17 — the judge is an independent API model

Recorded before any trace was judged. API access (OpenAI) is available, so
the annotator of record is an **independent API model**, not the BF16 rung:
this removes the judge-is-a-party-to-the-comparison limitation from the
08-16 amendment. The BF16-on-llama.cpp path remains the documented fallback
and keeps its limitation wording. Mechanics unchanged; additionally all judge
outputs are namespaced by judge model
(`judge_coding.<model>.csv`, `judge_raw.<model>.jsonl`,
`judge_report.<model>.md`) so a resume log can never replay one judge's
verdicts as another's, and multiple judges' sheets can coexist for agreement
checks. The judge model's identity and endpoint stay in the `annotator`
column; the raw log remains the reproducibility anchor for verdicts obtained
from a non-deterministic external API.

## Known limits, accepted now

- Reasoning length is visible in the blinded files (it is the text); a coder
  who knows the project can partially guess rungs on extreme pairs. The blind
  removes labels, not all inference — noted in the paper as such.
- One annotator is the likely reality; `annotator` stays a column so a second
  coder (or an LLM judge validated against the human sheet) can be added and
  agreement computed.
- `first_error_pos` on ~100k-token traces is coarse. Two decimals of the
  scrollbar is the honest precision, no finer.
