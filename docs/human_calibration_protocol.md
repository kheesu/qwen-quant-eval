# Human calibration protocol (project map Section H / §12)

LLM judges cannot be treated as ground truth without a human-agreement study.
This protocol defines how to produce the **200–400 human-labeled reasoning
traces** that (a) calibrate the pointwise trace judge and (b) anchor the
failure taxonomy (Section I). It is deliberately no-hardware, no-inference work:
it operates on traces already captured in `runs/*/responses.jsonl`.

The label records this protocol produces feed **directly** into
`qeval judge calibrate` — one human label maps onto the `actual_*` fields of
`qeval.judges.calibration.CalibrationLabel`, and the judge's verdict supplies
the `predicted_*` fields. The machine-readable schema is
`docs/human_calibration_schema.json`.

## 1. Sampling frame

Draw traces from completed runs, stratified so no stratum is empty. Target
~300 traces (min 200, max 400). Stratify jointly by:

| Dimension | Buckets |
|---|---|
| Quantization | BF16, a mid level (≈Q4), an aggressive level (≈IQ2/IQ3) |
| Objective correctness | correct, incorrect (from the Layer-1 verifier) |
| Trace length | short, medium, long (tertiles of token count) |
| Task family | math, code, reasoning (GPQA-style), tool-use |
| Engine | llama.cpp, vLLM |
| Judge agreement | judges agree, judges disagree (oversample disagreement) |

Selection **within** a stratum is a seeded shuffle (reuse
`scripts/freeze_subset.py`'s determinism), so the calibration set is frozen and
reproducible. Record the seed and the resulting `example_id` list under
`datasets/human_calibration/subset.json`.

Oversample the "judges disagree" and "correct answer" cells: the phenomena that
matter most — hidden degradation (correct answer, invalid reasoning) and
judge unreliability — live there and are rare under uniform sampling.

## 2. Blinding

- Annotators see the problem, the trace, and the final answer **only**.
- Quantization level, engine, and MTP setting are **hidden** (stripped from the
  presented record; retained only in the frozen mapping keyed by `example_id`).
- Present traces in a randomized order that does not group by any stratum.

## 3. What each annotator labels

Per trace, matching the judge's own rubric fields so human and judge are
directly comparable (`qeval.judges.schemas.JudgeVerdict`):

- `trace_valid` (bool) — is the reasoning valid as a whole?
- `first_error_step` (int | null) — 1-based index of the earliest genuinely
  erroneous step (null if valid). Steps are the segmentation from
  `qeval.judges.segmentation` — annotators label against the **same** step
  boundaries the judge sees, so `first_error_step` is comparable.
- `error_type` (enum) — from the Section-I taxonomy (see schema `enum`).
- `severity` (none | minor | major | critical).
- `later_recovery` (bool) — did the model recover after the first error?
- `answer_supported_by_trace` (bool) — does the final answer actually follow
  from the reasoning? (This is the hidden-degradation signal.)
- `looping` (bool) — repetition/oscillation/endless self-correction present?
- `annotator_confidence` (0–1) and free-text `notes`.

## 4. Double annotation + adjudication

- Every trace is labeled independently by **two** annotators.
- Compute inter-annotator agreement (Cohen's κ on `trace_valid`; exact and
  ±1-step agreement on `first_error_step`). Report it — it is the ceiling on
  achievable judge–human agreement.
- Disagreements on `trace_valid` or on `first_error_step` by >1 step go to a
  **third adjudicator**, whose label is authoritative. Keep all three.

## 5. From labels to a calibration run

1. Freeze the subset and export the selected traces (`qeval export
   trajectories` restricted to the subset ids).
2. Collect human labels into `datasets/human_calibration/labels.jsonl`
   (one record per `docs/human_calibration_schema.json`; the adjudicated label
   is the authoritative one).
3. Run the judge over the same traces, then pair each judge verdict with the
   human label to build `CalibrationLabel` rows
   (`actual_*` = human, `predicted_*` = judge) and call `qeval judge calibrate`.
4. Report from the resulting `CalibrationReport`: trace-validity accuracy,
   false-positive / false-negative rates, and first-error localization
   (exact and ±1 step). A judge stays `not_yet_calibrated` in
   `manifests/judge_models.yaml` until this runs and clears the pre-registered
   thresholds.

## 6. Pre-registered acceptance thresholds (fill in before labeling)

Per §14, decide these **before** seeing results, then record them here:

- Min judge–human trace-validity agreement to call a judge "production": `TBD`
- Max acceptable judge false-negative rate (judge says valid, human says
  invalid — the dangerous direction): `TBD`
- Min first-error ±1-step localization accuracy: `TBD`

## 7. Outputs (all committed except raw traces)

```
datasets/human_calibration/
  subset.json          # frozen example_id list + seed + stratum counts
  labels.jsonl         # human labels (schema below) — annotator + adjudicated
  agreement.json       # inter-annotator κ and localization agreement
  calibration.json     # CalibrationReport from `qeval judge calibrate`
```
