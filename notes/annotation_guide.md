# Annotation guide: decisive-step attribution for agent runs

You are annotating transcripts of a coding agent that was asked to fix a GitHub
issue in a repository, working only through a bash shell. For each transcript,
decide whether the run contains a **decisive error**, say **where** it is, and
name **what kind** of error it is.

This guide is the only reference you need. It is the same taxonomy and the same
decision rules an automatic rater will apply to the same transcripts. Please do
not look at any automatic ratings, and do not look up the issue, the repository,
or its fix online: you must judge from the transcript alone, exactly as the
automatic rater does.

## 1. What a transcript looks like

Each item is one Markdown file. It contains, in order:

- the task statement given to the agent (**## Your task**), the taxonomy, and
  the decision rules, which are repeated in every file;
- **## Issue given to the agent**: the issue text the agent had to fix;
- **## Transcript (N recorded steps)**: the agent's steps, numbered `### Step k`.
  Each step shows
  - `REASONING (n chars)`: the agent's private thinking, clipped. The number is
    the unclipped length; `[…]` marks where text was cut.
  - `THOUGHT:` what the agent said out loud (also clipped).
  - `$ command`: the shell command it ran, verbatim and never clipped.
  - `-> rc=N:` the command's return code and clipped output.
- an end notice when the run did not submit:
  - `### End — the 75-step limit was reached; no submission.`
  - `### End — the 3600 s wall-clock limit was reached after step k; no submission.`
  - `### Step k — CALL NEVER RETURNED`: the agent's k-th call was still generating
    when the time limit killed it. This phantom step has a number (k) and may be
    cited as `critical_step`.
- **## Submitted patch** (when the agent submitted): the diff it handed in;
- **## Automatic checks**: rule-based hints (repeated commands, submit after a
  failing test, etc.). They are hints, not verdicts; they can be wrong or
  incomplete, and you may disagree with them.

You are **not** told whether the run succeeded. Some runs did succeed. Part of
the task is to guess.

Transcripts are long (roughly 20 to 75 steps, 50k to 120k characters). Expect
10 to 25 minutes per item. Record the time you spent in the `minutes` column.

## 2. The decisive step

The decisive step is the **earliest step after which, given what the agent then
did, failure became unavoidable**. It is the first mistake that was never
recovered from, not the first mistake.

Two consequences:

- An early mistake that the agent later noticed and corrected is not decisive.
  Record it as a secondary error instead.
- If the agent made several uncorrected mistakes, the decisive step is the
  earliest one that, on its own, sealed the outcome.

If the run looks on track and nothing decisive went wrong, set
`critical_step = 0` and `root_cause = no_model_error`. This is the right answer
for runs that (you believe) succeeded, and for runs that were cut by a limit
while doing reasonable work at a reasonable pace.

## 3. Taxonomy: one root cause per run

**Capability errors** (the agent could not do the engineering):

| leaf | use when |
|---|---|
| `wrong_localization` | the agent never reads or edits the file or function the fix must touch, or commits to editing a different one |
| `wrong_fix` | right location, wrong change: incorrect semantics, incomplete coverage of the issue, or a change that breaks previously passing behaviour |
| `misread_output` | the agent acts contrary to what a tool output showed (a failing test read as passing, a traceback or grep result misread, a non-zero return code ignored) and its later plan rests on that misreading |
| `hallucinated_reference` | the agent invents a path, module, API, flag, or test name that does not exist and builds on it. A typo corrected in the next step does not count |
| `malformed_action` | the agent emits a command the shell cannot run as intended (broken heredoc, broken sed or quoting, no command, wrong format) at the decisive point |

**Process errors** (the agent could have done it but did not get there):

| leaf | use when |
|---|---|
| `repeat_loop` | three or more consecutive attempts at the same operation with the same result and no change of approach, consuming the budget |
| `dither_drift` | low-content wandering (ls, cat, echo, re-reads, broad searches, unrelated files) with no edit or no convergence; goal deviation without a loop |
| `runaway_generation` | a single call that never returned (the `CALL NEVER RETURNED` step) or a visibly enormous thinking step (reasoning of 10,000 characters or more) that left no budget |
| `unverified_or_abandoned` | the agent submits without running any test or reproduction after its edit, submits despite visible failing output, submits an empty or trivial patch, or gives up |

**No model error** (harness):

| leaf | use when |
|---|---|
| `no_model_error` | no decisive model error. The work was on track and at a reasonable pace, and a step limit, time limit, or environment failure is what ended it. Also the answer for runs you believe succeeded |

## 4. Decision rules

1. **Cut runs.** A run stopped by the step or time limit gets `no_model_error`
   only if the work up to the cut was on track (`recoverable_at_cut = y`).
   Otherwise name the error that made recovery impossible.
2. **Runaway is narrow.** `runaway_generation` is reserved for the call that
   never returned or a single thinking step of 10,000 or more characters.
   Wandering that ends in a step cut is `dither_drift`, not runaway.
3. **Cause over symptom.** When a capability error produces a process symptom,
   name the capability error. Loops caused by a hallucinated path are
   `hallucinated_reference`. Re-reads caused by a misread output are
   `misread_output`.
4. **Step 0 means no error.** `critical_step = 0` is legal only with
   `root_cause = no_model_error`, and `no_model_error` always has
   `critical_step = 0`.

Ties between two leaves: pick the one whose definition the decisive step
matches most literally, and say in `notes` which other leaf you considered.

## 5. The sheet, column by column

One row per item. The `pack_id` column is pre-filled; do not change it.

| column | allowed values | notes |
|---|---|---|
| `annotator` | your name or initials | same string on every row |
| `date` | `YYYY-MM-DD` | the day you annotated the item |
| `critical_step` | integer, `0` to N+1 | 1-based step number from the transcript; `0` = no decisive error; N+1 only for the `CALL NEVER RETURNED` phantom step |
| `root_cause` | one leaf name from section 3, spelled exactly | |
| `recoverable_at_cut` | `y`, `n`, `na` | only for runs that ended with an `### End` or `CALL NEVER RETURNED` notice: was the work on track when it was cut? `na` for runs that submitted |
| `localization_reached` | `y`, `n`, `na` | did the agent at any point read or edit the place the fix belongs? `n` if it never got there; `na` if you cannot tell |
| `confidence` | `low`, `medium`, `high` | your confidence in `critical_step` and `root_cause` together |
| `outcome_guess` | `resolved`, `failed` | your best guess at the run's outcome; never leave blank |
| `evidence` | free text | a short **verbatim quote** from the decisive step (a command, an output line, or a thought). Leave empty only when `critical_step` is 0 |
| `secondary` | `step:leaf:impact` entries joined by `\|` | see section 6; empty if none |
| `notes` | free text | anything you want to tell us: the runner-up leaf, doubts, transcript problems |
| `minutes` | integer | time spent on this item |

Spell the leaf names exactly as listed; the checker rejects anything else.

## 6. Secondary errors

Up to five other mistakes in the run, including early mistakes the agent later
corrected and later mistakes that did not change the outcome. Format:

```
12:misread_output:low|30:repeat_loop:medium
```

Each entry is `step:leaf:impact`. Impact:

- `low`: no effect on the outcome;
- `medium`: cost budget (steps or time) but did not decide the outcome;
- `high`: would alone have caused failure.

Do not repeat the decisive step as a secondary error.

## 7. Suggested procedure

1. Read the issue. Form a rough idea of what a fix needs to touch.
2. Skim the whole transcript once, reading commands and outputs, to see the
   arc: where the agent looked, what it edited, whether it tested, how it ended.
3. Decide `localization_reached` and `outcome_guess`.
4. Find the decisive step by working backwards from the end: what was the last
   point at which a different action would still have led to success? The
   decisive step is the earliest uncorrected mistake at or before that point.
5. Choose the leaf by the definitions in section 3 and the rules in section 4.
6. Copy a verbatim quote from that step into `evidence`.
7. Note secondary errors you noticed on the way.
8. Fill `confidence`, `notes`, `minutes`.

## 8. Frequently asked questions

**The agent's patch looks right to me but it never ran a test.** If you
believe the patch is correct, guess `resolved` and use `no_model_error`
with step 0. `unverified_or_abandoned` is for submissions you believe are
wrong or incomplete where the missing verification is what let the error
through. Submitting without testing is a secondary error otherwise.

**The run was cut by the 75-step limit while the agent was editing sensibly.**
That is `recoverable_at_cut = y` and `no_model_error`, step 0, if the pace
was reasonable. If the agent spent most of its budget wandering or looping
before the sensible edits, the wandering is decisive: `dither_drift` or
`repeat_loop` at the step where it began, `recoverable_at_cut = n`.

**The automatic check flags a step I disagree with.** Ignore it. The checks
are mechanical and known to produce false positives.

**The reasoning is clipped and I cannot see what the agent intended.** Judge
from commands and outputs. Mention the gap in `notes` if it mattered.

**The agent edited a test file instead of the source.** Usually
`wrong_localization` at the first such edit, unless the issue genuinely asks
for a test change.

**Two capability errors, one early and corrected, one late and fatal.** The
late fatal one is decisive. The early one is a secondary error with its
own impact rating.

**I cannot decide between two leaves.** Choose one, set `confidence = low`,
name the other in `notes`.

## 9. Before you return the sheet

Run the checker that ships with the package:

```
python3 check_sheet.py annotation_sheet.csv items/
```

It verifies that every item has a row, every value is in range, step 0 pairs
with `no_model_error`, and the `secondary` field parses. Fix anything it
reports, then return `annotation_sheet.csv`.
