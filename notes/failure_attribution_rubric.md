# Failure-attribution rubric for the final SWE-bench Verified board (pre-registered)

Fixed **before** any judge reads any trajectory of the final board, 2026-10-14,
alongside the pack builder (`qeval.analysis.failure_pack`) and the judge module
(`qeval.judges.failure_attribution`). Amendment rules are those of
`notes/trace_rubric.md`: if a leaf proves unusable, stop, amend with the reason,
discard completed sheets, start again. No leaf and no hypothesis is added after
unblinding. Salt `qeval-failure-attribution-v1` (changing it after any call is
forbidden).

## What is being tested

Part A (journal 10-14 §6) located the 2-bit degradation deterministically: IQ2_M
fails through the 75-step limit rather than through wrong patches, edits the
reference file 3–6 steps later, and its capability-type rule violations are flat
while its process-type violations rise. What the rules cannot say is **what the
decisive error was** in each failed trajectory — the step after which failure
was unavoidable (Who&When's decisive step, AgentRx's first unrecoverable step)
and its root cause. This rubric has one LLM judge (gpt-5.6-luna, annotator of
record; a second rater only if reviewers ask) attribute every failed trajectory,
validated by self-consistency, by rule-consistency with the Part A log, and by a
human-annotated calibration subset scored with the AgentRx and TRAIL metrics.

## Taxonomy (10 leaves, 3 classes)

One `root_cause` per trajectory, at the **decisive step**: the earliest step
after which, given what the agent then did, the failure became unavoidable — the
first mistake that was never recovered from, not the first mistake.

| leaf | class | definition | TRAIL | AgentRx |
|---|---|---|---|---|
| `wrong_localization` | capability | never reads or edits the file/function the fix must touch, or commits to editing a different one | info processing (retrieval) | intent–plan misalignment |
| `wrong_fix` | capability | right location, wrong change: incorrect semantics, incomplete coverage, or a change that breaks PASS_TO_PASS tests | decision making | intent–plan misalignment |
| `misread_output` | capability | acts contrary to what a tool output showed (a failing test read as passing, a traceback or grep misread, a non-zero rc ignored) and the plan rests on that misreading | tool-output misinterpretation | misinterpretation of tool output |
| `hallucinated_reference` | capability | invents a path, module, API, flag, or test name that does not exist and builds on it (a typo corrected next step does not count) | hallucination | invention of new information |
| `malformed_action` | capability | emits a command the shell cannot run as intended (broken heredoc/sed/quoting, no command, format non-compliance) at the decisive point | output generation (format) | invalid invocation |
| `repeat_loop` | process | three or more consecutive attempts at the same operation with the same result and no change of approach, consuming the budget | context management (resource abuse) | plan adherence failure |
| `dither_drift` | process | low-content wandering (ls/cat/echo/re-reads, broad searches, unrelated files) with no edit or no convergence; goal deviation without a loop | task management (goal deviation) | intent–plan misalignment |
| `runaway_generation` | process | a single model call that does not terminate (killed at the wall) or an outsized thinking step that leaves no budget | resource exhaustion | plan adherence (no exact slot) |
| `unverified_or_abandoned` | process | submits without running any test or reproduction after the edit, submits despite visible failing output, submits an empty or trivial patch, or gives up | instruction non-compliance | plan adherence failure |
| `no_model_error` | harness | no decisive model error before the cut or environment failure: pace was reasonable, work was on track, and the step/wall limit or a patch-apply/environment failure is what ended it | timeout / system | system failure, guardrails |

Decision rules: (1) a cut trajectory gets `no_model_error` only if
`recoverable_at_cut = y`; otherwise the leaf names what made recovery
impossible. (2) `runaway_generation` is reserved for the call that never
returned (step `n_steps + 1`) or a visible ≥10k-character thinking step;
dithering that *ends* in a step cut is `dither_drift`. (3) Prefer the capability
leaf when a capability error precedes the process symptom (loops caused by a
hallucinated path are `hallucinated_reference`). (4) `critical_step = 0` means
no decisive model error and is legal only with `no_model_error` (or in the blind
condition, where it is the judge's "this run looks fine" verdict). AgentRx's
`under-specified intent` and `intent not supported` are not applicable to
SWE-bench Verified (human-validated specs, one bash tool) and are not leaves.

Secondary errors (TRAIL spans): up to five `{step, code, impact}` with impact
low (no effect on the outcome) / medium (cost budget) / high (would alone have
caused failure).

## Pack

- Source: the 12 final board cells selected by condition (`final_board.py`),
  profile `calls75-wall3600s-tools300`, seeds 42/43/44; the raised-wall cell is
  judged later as a separate profile, never pooled.
- `main`: every failed trajectory (266 at registration). `blind`: 40 resolved
  controls + 40 submitted-but-failed (10 per rung each, in pack-id order within
  rung). `nolog`, `bisect`, `retest`: the same 40 failed. Calibration (human):
  4 rungs × {cut, submitted-failed} × 4 + 4 resolved controls (one per rung) =
  36, in pack-id order within strata — rule-selected, not hand-picked.
  (Amended 2026-10-18, before any annotation or judge call: the controls were
  registered as the first four resolved items in pack-id order regardless of
  rung, which drew BF16 / IQ2_M / Q4_K_M ×2 and no Q8_0.)
- Blinding: `pack_id = sha256(salt : benchmark : rung : seed : instance)[:10]`.
  The judge sees issue, numbered transcript (every step kept; reasoning,
  thought, observation clipped per step; commands verbatim), patch, and in
  `main` the outcome (stage, failing test names or the cut notice), the
  reference patch, and the Part A validation log. Never rung, seed, run id,
  model name, decode timings, timestamps. All conditions are issued from one
  shuffled call list.
- Outcome and reference patch are shown in `main` because attribution of a
  decisive step is defined relative to the failure that occurred (all three prior
  works give the judge the outcome) and the failing test names are what separate
  `wrong_fix` from `unverified_or_abandoned`; they reveal nothing about the rung.
  `blind` withholds outcome, reference, and gold-derived checks and asks for an
  `outcome_guess` — that condition measures anchoring and false attribution.
- Conditions: `main` = AgentRx checklist + violations, all at once. `blind` as
  above. `nolog` = `main` without the validation log (value of the log).
  `bisect` = Who&When binary search over transcript prefixes ("does this prefix
  already contain the decisive error?", ≤ 6 calls). `retest` = `main` repeated
  (self-consistency; the single-trajectory analogue of the A/B swap).

## Pre-registered hypotheses (per seed; Holm within family; never pooled)

- **H1a (process share rises at 2 bits):** the share of process-class root
  causes among IQ2_M failures exceeds BF16's. Per seed Fisher exact 2×2;
  confirmatory Cochran–Mantel–Haenszel stratified by seed; replication = same
  direction in 3/3 seeds and CMH p < 0.05 after Holm over the three rung
  contrasts (IQ2_M, Q4_K_M, Q8_0 vs BF16). Expected: holds for IQ2_M, null for
  Q4_K_M.
- **H1b (capability share):** same tests on the capability class. Expectation
  stated in advance: **null** (Part A's capability-type checks are flat, 08-19's
  engineering codes were flat). A positive result overturns the "process, not
  ability" reading and is the paper's headline if it appears.
- **H1c:** `no_model_error` share tracks the deterministic runaway count across
  the 12 cells (Spearman, descriptive).
- **H2 (earlier decisive step):** `critical_step / n_steps` is smaller at IQ2_M
  than BF16: per-seed permutation test on the difference of medians (10,000
  resamples), bootstrap CI per cell; replication = 3/3 seeds same sign, ≥ 2/3
  with p < 0.05. Secondary: submitted-failed trajectories only.
- **H3 (same instance, same reason):** on instances failed by both BF16 and
  rung R in the same seed, leaf agreement rate and Cohen's kappa; prediction
  BF16×Q8_0 agreement > BF16×IQ2_M, direction in 3/3 seeds, no stronger claim.
- **H4 (judge validity, blind condition):** false attribution on resolved
  controls (non-harness leaf with `critical_step > 0`) ≤ 0.25 (Clopper–Pearson),
  detection on the 40 failed ≥ 0.75, `outcome_guess` accuracy vs 0.5 exact
  binomial; anchoring = main-vs-blind kappa and Acc@±3 on the 40 failed.
- Ride-along, no claim: per-leaf McNemar on both-failed instances (Holm over
  10 leaves).

## Validation

- Self-consistency: `main` vs `retest` kappa on root_cause / class, exact and
  ±1/±3/±5 step agreement, mean |Δ|; per stage group (cut vs submitted).
- Rule consistency: `critical_step ≤ min(high-severity violation step)` when one
  exists (rate and exceptions with rationale); `localization_reached` vs the
  deterministic first gold-file view; `wrong_localization` implies no gold edit.
- Human calibration (36, blinded identically, annotated before seeing judge
  output): exact / Acc@±1/±3/±5 / mean step distance (AgentRx); leaf macro-F1,
  class F1, location accuracy, joint accuracy (leaf ∧ exact step) and relaxed
  joint (leaf ∧ ±1) (TRAIL); span P/R on (step ± 1, code).
- Parse-failure rate < 5%; malformed verdicts stay unjudged, never repaired.
