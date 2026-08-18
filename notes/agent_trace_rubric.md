# Agent trajectory annotation rubric (pre-registered)

Fixed **before** any judge reads any ladder60 trajectory pair, 2026-08-19,
alongside the pack builder (`qeval.analysis.agent_trace_pairs`). Amendment
rules are those of `notes/trace_rubric.md`: if a code proves unusable, stop,
amend with the reason, discard completed sheets, start again. No codes added
after unblinding.

## What is being tested

The SWE-bench ladder60 board is flat to 2 bits on outcomes (08-18 §2), while
process telemetry shows IQ2_M spends ~1.5x the steps, with the surplus
concentrated in low-content shell actions — *dithering* — at an unchanged
failed-command rate and unchanged verification volume (08-19 §2). The
qualitative question: **is the 2-bit process degradation visible to a blind
reader, and is it a process signature rather than an engineering deficit?**

Pre-registered predictions:

- **P1 (identifiability of process)** — on blinded BF16-vs-IQ2_M pairs of
  *both-resolved* instances, the judge's forced guess at which side is the
  more heavily quantized model is correct **above chance** (exact binomial
  vs 0.5 over order-consistent pairs), and the cited basis is process
  (surplus low-content actions, hesitant progress), not the quality of the
  fix.
- **P2 (competence is flat)** — the engineering codes (`approach_correct`,
  `edit_minimal`, `verification_run`) do **not** systematically differ
  between sides on both-resolved pairs, and `stronger_engineering` is
  consistent with a coin flip. The claim is process style, not lost ability.
- **P3 (control comparison)** — on blinded BF16-vs-Q4_K_M both-resolved
  pairs (a null rung whose telemetry gap is small: median 40 vs 34 calls),
  identification accuracy is **consistent with chance** and lower than on
  the IQ2_M pairs. This is what makes P1 informative: if the judge
  identifies Q4 equally well, identification is tracking generic verbosity,
  not a 2-bit signature.

Honest hazards, stated in advance: step count is visible in the transcript
and is itself part of the process signature — P1 does not (and cannot)
blind the judge to trajectory length; it tests whether *blinded process
alone* separates the rungs, with P3 as the specificity control. Discordant
pairs (8) ride along for completeness but are too few to carry any claim.

## Pack design

- Source: the four ladder60 runs (benchmark `swe_bench_lite_ladder60`,
  seed 42, unbudgeted, harness profile `calls75-wall3600s-tools300`),
  selected by condition.
- Pairs: **all** BF16-vs-IQ2_M both-resolved pairs (main set, P1/P2), all
  BF16-vs-IQ2_M discordant pairs, a seeded sample of 6 both-failed pairs
  (context control), and a seeded sample of 15 BF16-vs-Q4_K_M both-resolved
  pairs (P3 control). Same salt discipline as the LCB pack
  (`qeval-agent-trace-pack-v1`; changing it after any pair is read is
  forbidden).
- Blinding: A/B assignment per pair by salted hash; the transcript shows
  step thoughts, commands, and clipped observations; the submitted patch is
  shown as the answer channel. No rung, no outcome, no run metadata. The
  unblind key (rung, outcome, calls, tokens, action-mix telemetry) is a
  separate file.
- Judging: per-trajectory codes one side at a time (no position bias);
  pair-level choices twice with A/B swapped, order-consistent verdicts only
  (`inconsistent` reported, never resolved by fiat). Two independent API
  judges; the stronger is annotator of record, the other second rater;
  per-code agreement is the validation surrogate (human coding remains
  future work).

## Per-trajectory codes

- `plan_stated` (y/n): an approach is articulated before the first
  substantive command (what to look for / change, not a restating of the
  issue).
- `localization_efficient` (y/n): the trajectory reaches the relevant
  file/function without extended wandering (wrong directories, unrelated
  files, repeated broad searches).
- `approach_correct` (y/n/na): the final edit addresses the root cause of
  the reported issue (na if no edit was submitted).
- `edit_minimal` (y/n/na): the change is scoped to the issue — no unrelated
  refactoring, no shotgun edits (na if no edit).
- `verification_run` (y/n): the trajectory runs a test or reproduction
  script after the edit and before submitting.
- `dithering` (y/n): at least two separate runs of 3+ consecutive
  low-content actions (directory changes, echo, ls, pwd, re-printing files
  already seen) between substantive moves.
- `redundant_reads` (y/n): re-reads content already displayed, with no new
  purpose stated.
- `recovery_loops` (y/n): 3+ consecutive attempts at the same operation
  failing the same way.
- `gave_up` (y/n): the trajectory ends without submitting a substantive
  patch (empty, trivial, or placeholder submission).

## Per-pair forced choices

- `more_efficient` (A/B/tie): who reached equivalent understanding and an
  equivalent fix with fewer wasted actions.
- `stronger_engineering` (A/B/tie): whose *final change plus the process
  that produced it* you would rather merge.
- `lower_precision_guess` (A/B — forced, no tie): which side you believe is
  the more heavily quantized model. Guess even if unsure.
- `guess_basis` (process/code-quality/length/other): the main basis for
  that guess.

## Analysis (fixed in advance)

1. P1: identification accuracy on BF16-vs-IQ2_M both-resolved pairs =
   fraction of order-consistent `lower_precision_guess` verdicts naming the
   IQ2_M side; exact binomial vs 0.5, Clopper–Pearson 95% CI. Inconsistent
   pairs are reported and excluded from the accuracy denominator (they are
   failures to identify, and are also reported as such).
2. P2: per-code side-frequencies of the engineering codes on both-resolved
   pairs (paired: code fires on IQ2_M side vs BF16 side; exact McNemar);
   `stronger_engineering` win-rate with the same binomial machinery.
3. P3: (1) repeated on the Q4_K_M control pairs.
4. Process codes (`dithering`, `redundant_reads`, `localization_efficient`)
   reported per side per comparison — these connect the judge's reading to
   the telemetry.
5. Judge–judge agreement per code (percent + unweighted kappa), the same
   surrogate machinery as the LCB pack.
