# How Low Can You Go? Quantization of a 27B Coding Model Is Free Until It Isn't — and When It Isn't, It's Abandonment

**Workshop paper draft.** Every number in this draft regenerates from
`uv run python scripts/evaluations/paper_pack.py` (see
`reports/paper_manifest.json` for the run ids behind each cell; the judge raw
logs behind §5 are committed, anchored by sha256 in the manifest). Citations
are inline author-year with a References section; venue formatting is the
remaining pre-submission step.

## Abstract (draft)

We evaluate GGUF weight-only quantization of Qwen3.6-27B on llama.cpp across
six bit-widths (BF16 → IQ2_M) on code generation (HumanEval+, MBPP+,
LiveCodeBench), tool calling (BFCL AST), and agentic software engineering —
20 short-horizon repair tasks and 60 SWE-bench Lite instances run in official
per-instance containers and scored by the official harness. Quantization is
lossless within our resolution down to 3 bits on every task family — and at
2 bits it remains lossless on tool calling and on real repository work
(SWE-bench Lite: 55.0% vs 58.3% for BF16, McNemar p = 0.73, at a difficulty
that holds BF16 to 58%). The single outcome failure is 2-bit on hard
competitive programming, and a seed replication shows its *magnitude* is
draw-sensitive (15.2 points, p = 0.0005 at the published seed; 6.3 points,
p = 0.14 at a replication seed) while its *mechanism* is invariant: at both
seeds the 2-bit model pins its median reasoning at the token cap (77–78 of
112 items at-budget vs 7–9 for BF16). Through blinded, pre-registered
qualitative analysis with two independent LLM judges — on paired reasoning
traces and, separately, on paired agent trajectories — we show what
quantization damages is not coding competence but the **calibration of
effort**: on hard single-shot problems the 2-bit model over-reasons until the
budget kills the trace mid-derivation (*abandonment*); in agent settings,
where short turns leave no cap to hit, the same over-production surfaces as
~1.5x the actions per solved task (*dithering*) — blind judges pick the BF16
side as more efficient (p = 0.0025) while engineering-competence codes stay
flat and a null-rung control stays at chance. We additionally show that
measurement artifacts moved our scores up to ~20x more than precision did;
that saturated benchmarks affirmatively mislead (HumanEval+ scores 2-bit at
BF16 parity and would license "2-bit is lossless"); and that single-seed
outcome significance at n≈112 can swing from p = 0.0005 to p = 0.14 across
seeds while process-level measurements do not move.

## 1. Introduction

A 27B-parameter coding model is 51 GB at BF16 and 11 GB at 2 bits. For anyone
serving such a model from local hardware — a single consumer GPU, a
workstation, an air-gapped environment — the practical question is not
whether quantization costs quality in the abstract, but *which is the
cheapest rung that is safe for the work being done*. The folk answer among
practitioners is a heuristic: 4-bit is fine, "anything below Q4 is unusable
for agentic coding". Neither half of that heuristic, as far as we can tell,
has been established with paired statistics on modern reasoning models — and
our results say the first half is too conservative and the second half is
wrong in an interesting way.

We evaluate one model (Qwen3.6-27B) in one inference stack (llama.cpp) across
six weight-quantization rungs spanning 51 GB to 11.1 GB, on three task
families chosen to separate failure hypotheses: single-turn code generation
at three difficulty levels (HumanEval+, MBPP+, LiveCodeBench), structured
tool calling (BFCL AST), and agentic software engineering at two horizons —
20 short self-validating repair tasks, and 60 stratified SWE-bench Lite
instances run under a mini-SWE-agent harness inside the official per-instance
containers and scored by the official SWE-bench harness. All comparisons are
paired at the item level (exact McNemar, Holm-corrected), with sampling
parameters, thinking budgets, and context held identical across rungs —
because, as §4.5 documents, measurement settings moved our scores up to ~20x
more than precision did — and the claim-bearing cells are replicated at an
independent sampling seed.

The headline is a dissociation. Quantization is lossless within our
resolution down to 3 bits on *everything* we measured — and at 2 bits it
remains lossless on tool calling (at two seeds), on agentic repository work
at a difficulty that holds BF16 to 58%, and on easy-to-moderate code, while
degrading on hard competitive programming. The size of that one degradation
is itself seed-sensitive — 15.2 points (p = 0.0005, losing to all five higher
rungs after Holm correction) at the published seed, 6.3 points (p = 0.14) at
a replication seed — but its *mechanism* is not: at both seeds the 2-bit
model's median LiveCodeBench completion sits pinned at the reasoning cap
(77–78 of 112 items at-budget vs 7–9 for BF16). The failure is therefore
neither format breakdown nor uniform capability decay. Through blinded,
pre-registered qualitative analyses (§5) — paired reasoning traces for the
single-shot failure, paired agent trajectories for the multi-turn null — we
identify one mechanism with two task-shaped expressions: **effort
miscalibration**. On hard single-shot problems the 2-bit model reasons until
the output budget kills the trace mid-derivation and the answer never
receives a conclusion (*abandonment*); in agent settings, where turns are
short and there is no cap to hit, the same over-production surfaces as ~1.5x
the actions per solved task (*dithering*) — visible to blind judges as
inefficiency, invisible in outcomes, and absent from engineering-competence
codes in both settings.

Contributions:

1. **A six-rung quantization ladder across code, tool calling, and real
   agentic work, with paired statistics and a seed replication** (§4):
   lossless to 3 bits everywhere; a single, difficulty-gated, seed-sensitive
   2-bit degradation on hard code; no 2-bit break on SWE-bench Lite at a
   discriminating difficulty; scheme matters as much as bit-width (IQ3_XS
   dominates Q3_K_M at smaller size).
2. **The mechanism, in both task shapes** (§5): a blinded, pre-registered
   two-judge methodology — discordance/outcome-stratified sampling,
   order-consistency gating, null-comparison validity controls — establishing
   effort miscalibration rather than incompetence: abandonment on single-shot
   traces (judge agreement κ = 0.90 on the load-bearing code), dithering on
   agent trajectories (blinded efficiency verdicts p = 0.0025/0.029 across
   two judges, control at chance), with a failed pre-registered prediction
   (per-pair identifiability of the quantized side) reported as such.
3. **Methods findings the field can reuse** (§4.1, §4.5, §5.3): measurement
   artifacts ~20x the effect under study; saturated benchmarks affirmatively
   license false losslessness claims; single-seed McNemar significance at
   n≈112 can swing an order of magnitude across seeds while process-level
   measurements are seed-stable; count-based and fine-position rubric codes
   do not survive 100k-token traces.

## 2. Related work

**Post-training weight quantization.** GPTQ (Frantar et al., 2023), AWQ
(Lin et al., 2024), and the K-quant/i-quant families as implemented in
llama.cpp (Gerganov et al., 2023) are the de-facto deployment path for local
inference. Evaluation practice in this literature leans on perplexity or
single benchmark suites reported unpaired; perplexity in particular is known
to compress task-relevant differences between a model and its compressed
variants (Jaiswal et al., 2024; Dutta et al., 2024). We evaluate downstream
tasks only, paired per item, and treat perplexity/teacher-forced divergence
as future work.

**Code and agent benchmarks.** EvalPlus provides the hardened HumanEval+/
MBPP+ variants we use; LiveCodeBench provides contamination-aware,
difficulty-stratified competitive programming; BFCL isolates tool-call
structure; SWE-bench Lite provides real repository repair, which we run
end-to-end — agent in the official per-instance containers under
mini-SWE-agent, resolution decided by the official evaluation harness
(Liu et al., 2023; Jain et al., 2025; Patil et al., 2025; Jimenez et al.,
2024; Yang et al., 2024).
Benchmark saturation is usually discussed as a resolution limit; §4.5 gives a
sharper reading — a saturated benchmark actively licenses the wrong
conclusion about quantization safety.

**LLM-as-judge.** Position bias, self-preference, and order effects are
documented hazards (Zheng et al., 2023; Wang et al., 2024; Panickssery et
al., 2024). Our §5
protocol inherits the standard mitigations (blinding, A/B randomization,
both-order judging with consistency gating) and adds two less common ones:
judges independent of the system under test, and a null-comparison stratum as
an internal validity control — the judge must coin-flip where the paired
statistics say there is nothing to find.

**Reasoning-length pathologies.** Overthinking and under-thinking in
reasoning models — effort miscalibrated to difficulty — is an emerging
literature (Chen et al., 2024; Wang et al., 2025; Sui et al., 2025). Our
contribution
is causal localization in the quantization setting: the same weights that
calibrate effort correctly at BF16 lose that calibration at 2 bits, while
leaving plan quality and algorithm choice measurably intact.

## 3. Setup

**Model and rungs.** Qwen3.6-27B in GGUF form on llama.cpp (CUDA), six
rungs: BF16 (51 GB), Q8_0 (27 GB), Q4_K_M (18 GB), Q3_K_M (14.8 GB), IQ3_XS
(13.5 GB), IQ2_M (11.1 GB). Quantized weights are community-standard imatrix
builds pinned by content hash; every run records the exact file sha256, and
the methods appendix regenerates from run metadata, failing loudly if any two
cells of a board disagree on a setting.

**Decoding.** The vendor's recommended thinking-mode preset for coding,
identical across all rungs: temperature 0.6, top-p 0.95, top-k 20, 131,072
context, output cap 126,976 tokens, fixed seed. Reasoning is bounded by
per-benchmark thinking budgets held constant across rungs (HumanEval+ 24,576;
MBPP+ 49,152; LiveCodeBench 98,304; BFCL 16,384; agent tasks 8,192 per step)
— lower-bit models inflate chain-of-thought, so an unequal allowance would
measure budget, not precision. Alongside accuracy we always report the
at-budget rate, because an equal budget is not an equal constraint (§4.1).

**Tasks.** HumanEval+ and MBPP+ (EvalPlus), LiveCodeBench (112 items,
difficulty-stratified), BFCL AST slice (the headline number excludes the
do-not-call pool, where a model that never calls anything scores 98.6%), and
agentic software engineering at two horizons: 20 self-validating
repository-repair tasks under mini-SWE-agent with a 15-step limit
(validator executed inside the sandbox), and **SWE-bench Lite** — a frozen,
repo-stratified 60-instance subset, agent in the official digest-pinned
per-instance container with a 75-model-call / 1-hour limit per instance, the
submitted patch scored by the official SWE-bench evaluation harness.
Budget-exhaustion is always recorded separately from task failure, and
evaluation-infrastructure failures are recorded as *unscored*, never as
zeros. The SWE-bench cells ran without a per-step thinking budget (recorded
as that condition, identical across rungs); agent turns are short enough
(median ~250 generated tokens per step) that no cap binds.

**Statistics.** Strict pass@1 (an item counts only if every test passes),
pooled over three frozen benchmark thirds — single thirds move a rung by 3–4
points on identical settings, so nothing below the pooled level is
interpreted. Comparisons are exact-binomial McNemar tests on the items both
rungs scored, Holm-corrected within each benchmark family. Published boards
are single draws at a fixed seed; the claim-bearing cells (BF16 and IQ2_M on
LiveCodeBench and BFCL) were additionally **replicated at an independent
seed**, read as a separate board and never pooled — the seed is a condition
dimension, and §4.1 reports both draws. The single-seed resolution floor
(~3 items) is why we report null results as "no detectable degradation at
our resolution" rather than equivalence.

**Hygiene.** Runs are selected by the condition they ran under (benchmark,
budget, subset, quantization, context, harness profile) — never by name or
path. This rule exists because it failed four times: silent misconfigurations
(an output cap, an override precedence bug, a probe matching a glob, a dead
engine scoring zeros) each produced plausible wrong numbers before selection
became condition-based. Datasets are anchored by content hash; every
published cell's run ids are listed in the manifest.

## 4. Results: the ladder

| Rung | HumanEval+ | MBPP+ | LiveCodeBench | BFCL (AST) | Agent (20) | size |
|---|---|---|---|---|---|---|
| BF16 | 0.9568 | 0.8725 | 0.9286 | 0.842 | 20/20 | 51 GB |
| Q8_0 | 0.9509 | 0.8851 | 0.8929 | 0.842 | 20/20 | 27 GB |
| Q4_K_M | 0.9503 | 0.8859 | 0.9196 | 0.842 | 20/20 | 18 GB |
| Q3_K_M | 0.9506 | 0.8523 | 0.8929 | 0.875 | 20/20 | 14.8 GB |
| IQ3_XS | 0.9506 | 0.8658 | 0.9375 | 0.846 | 20/20 | 13.5 GB |
| IQ2_M | 0.9509 | 0.8446 | **0.7768** | 0.871 | 20/20 | 11.1 GB |

*(Published board, seed 42. The SWE-bench Lite board — four rungs, its own
table — is in §4.3.)*

### 4.1 Code: one degrading rung on one benchmark; everything else null

Across three benchmarks, the only comparisons that survive Holm correction
all name the same cell: **IQ2_M on LiveCodeBench**, which at the published
seed loses to *all five* higher rungs at p < 0.005 — including to IQ3_XS,
its own quantization family one rung up. Everything else is null: on
HumanEval+ and MBPP+ the six rungs are statistically indistinguishable, and
on LiveCodeBench the five rungs above 2 bits are indistinguishable from each
other.

**The replication splits the claim into a fragile half and a robust half.**
Re-running the BF16 and IQ2_M LiveCodeBench cells with only the sampling
seed changed reproduces the direction but not the magnitude: the gap falls
from 15.2 points (discordants 20/3, p = 0.0005) to 6.3 points (12/5,
p = 0.14), and BF16 itself moves 4.5 points and flips 11 of 112 items
between seeds. What does not move is the mechanism signature: at both seeds
IQ2_M's *median* completion sits pinned at the 98,304-token reasoning cap
(98,844 and 98,744 tokens; 78/112 and 77/112 items at-budget) against
BF16's 7–9/112. We therefore state the outcome claim as a range — the 2-bit
penalty on hard competitive programming is 6–15 points depending on the
draw — and rest the paper's weight on the seed-stable process evidence
(§4.5, §5). The BFCL replication is null at both seeds.

Two further measurements say the 2-bit cell is a *floor*, not a
like-for-like score. First, the thinking budget — identical across rungs —
bound on ~70% of IQ2_M's LiveCodeBench items against 4–9% for every other
rung: the same allowance is a much harsher constraint on a model that
reasons 3x longer. Second, raising the budget does not buy the score back:
at 2.5x budget IQ2_M recovered nothing significant (p = 0.61) and still hit
the ceiling on 64% of items. More room to reason is consumed by more
reasoning, not by more solutions — the first quantitative hint of the
mechanism §5 establishes directly. IQ2_M was also the only rung to produce
answer-channel degeneracy at scale (18 looping answers vs 0–2 for every
other rung).

### 4.2 Tool calling: clean at every bit-width, including 2

On the BFCL AST slice every rung sits within noise of every other (0.842–
0.875; the numerically best cell belongs to Q3_K_M, which is what null
results look like). Format adherence — emitting syntactically and
semantically well-formed tool calls — survives 2-bit quantization entirely.
This rules out the simplest reading of the folk heuristic: whatever goes
wrong below Q4, it is not that the model stops producing structured output.

### 4.3 Agents: saturated at short horizons; flat to 2 bits on real repository work

**Short horizons (fixture board).** All six rungs solved all 20
repository-repair tasks (120/120), with zero budget exhaustion, zero harness
errors, and zero answer loops; total cost 0.86 GPU-hours. Per-step reasoning
length at 2 bits (median 58 / p99 367 tokens) is indistinguishable from BF16
(78 / 382) — the miscalibration of §5 is *difficulty-gated*. This board is
saturated, and by §4.5's own lesson it licenses "no catastrophic break at
≤15 steps on stdlib-level tasks" and nothing stronger.

**Real horizons (SWE-bench Lite).** On a frozen, repo-stratified 60-instance
subset — hard enough to hold BF16 to 58% — the four planned rungs are
statistically flat all the way down:

| Rung | resolved | rate | steps (med / p90) | step-limit exhaustions | p vs BF16 (Holm) |
|---|---|---|---|---|---|
| BF16 | 35/60 | 0.583 | 35 / 75 | 9 | — |
| Q4_K_M | 33/59 | 0.559 | 41 / 75 | 13 | 1.0 |
| Q3_K_M | 31/60 | 0.517 | 33 / 75 | 8 | 0.66 |
| IQ2_M | 33/60 | 0.550 | 51 / 75 | 17 | 1.0 |

Every pairwise comparison on this board is null (min uncorrected p = 0.22),
and discordance is tiny (≤6 instances per pair): the rungs succeed and fail
on largely the *same* instances, so item difficulty dominates precision.
Unlike the fixture board, this is **not** a saturation artifact — a
15–20-point drop was detectable at n = 60 and did not occur. The folk claim
"below Q4 is unusable for agentic coding" finds direct counter-evidence on
real repository work.

**But the 2-bit model pays for parity in process.** IQ2_M reaches the same
outcomes with a median of 51 model calls per instance against BF16's 35, and
hits the 75-call step limit 17 times against BF16's 9. Action-level
telemetry locates the surplus precisely: the failed-command rate is
*identical* (median 0.088 vs 0.095), verification volume is identical
(566 vs 570 test executions board-wide), edits are marginally fewer — the
entire surplus is low-content shell actions (+58%, 917 vs 580): small,
hesitant bookkeeping steps between real moves. §5.4 takes this signature to
blind judges. The at-this-horizon qualifier matters: with 17/60 IQ2_M
instances censored by the step limit against 9/60 for BF16 (a censoring that
*hurts* IQ2_M, making the null conservative), longer horizons are where a
gap would first appear (§6).

### 4.4 Scheme matters as much as bit-width

IQ3_XS (13.5 GB) matches or exceeds Q3_K_M (14.8 GB) on both discriminating
benchmarks while being smaller — and IQ2_M's collapse on LiveCodeBench
coexists with IQ3_XS posting the *best* LiveCodeBench cell on the board
(0.9375). Practitioners who index the ladder by file size or by nominal
bit-width alone will make wrong picks in both directions; the quantization
*scheme* is a first-class variable.

### 4.5 Measurement dominates precision until it is controlled

Two methods findings frame every number above. First, **measurement
artifacts were ~20x the effect under study**: MBPP+ moved 47 points
(0.416 → 0.885) across our own iterations from fixing an output cap, a
sampler mismatch, and a missing thinking budget — none of which concern
precision. Any quantization comparison that does not hold these constant
measures its harness, not its rungs. Second, **saturated benchmarks
affirmatively mislead**: HumanEval+ scores IQ2_M at BF16 parity (0.9509 vs
0.9568) and, taken alone, would have licensed "2-bit is lossless" — the
strongest wrong conclusion available — while on LiveCodeBench 52 of 112
items are solved identically by every rung and carry no signal at all. A
benchmark without demonstrated headroom does not merely fail to find a
difference; it manufactures evidence of equivalence. Third, **single-seed
significance is fragile where single-seed process measurement is not**
(§4.1): the same comparison on the same 112 items moved from p = 0.0005 to
p = 0.14 by changing nothing but the sampling seed, while the at-budget rate
that mechanistically explains it moved by one item. Where outcome
significance and a process measurement disagree in stability, trust the
process measurement — or buy more seeds.

## 5. The 2-bit mechanism: miscalibrated effort — abandonment and dithering, not incompetence

The quantitative result of §4.1 says *that* IQ2_M fails hard problems; token
counts say it reasons ~3x longer on LiveCodeBench while reasoning ~4x
*shorter* on easy MBPP+ — a calibration signature, not a capability one. This
section establishes *what happens inside* the failing traces, under a design
that makes the qualitative evidence bear weight: outcome-stratified sampling,
blinding, pre-registered predictions, an internal validity control, and a
two-judge reliability check.

### 5.1 Design

**Sampling by discordance.** From the pooled, binarized per-item scores that
the paired McNemar tests count, we extract every *discordant* item per
comparison — items exactly one rung solved — plus a hash-seeded sample of six
concordant-pass and six concordant-fail controls per comparison (113 pairs
total across the five BF16-vs-X comparisons; the BF16-vs-IQ2_M cell contributes
23 discordant pairs, 20 where only BF16 passed). Sampling from discordant
cells is what separates a mechanism section from anecdote: these are, by
construction, exactly the items on which the published p-values rest.

**Blinding.** Each pair is rendered as Trace A vs Trace B — task statement,
reasoning channel, answer channel — with rung identity, outcomes, and token
counts withheld; which side is A is hash-assigned per pair. The unblinding
key lives in a separate file consumed only by the analysis code.

**Pre-registered rubric.** Before any trace was read we fixed per-trace codes
(plan stated/followed, first-error position and kind, self-correction,
rumination, repetition onset, abandonment, answer/reasoning consistency,
answer discipline), two pair-level forced choices (*better calibrated*,
*stronger reasoning*, tie legal), and three predictions:
**P1** miscalibration codes concentrate on the failing side of BF16-vs-IQ2_M
discordant pairs; **P2** competence codes do not differ; **P3** the four null
comparisons show no asymmetry on any code — the control that makes P1
informative.

**Judging.** Two independent API models coded the pack: GPT-5.6-Sol
(annotator of record) and GPT-5.6-Luna (second rater); neither is a rung of
the ladder. Per-trace codes were judged one trace at a time (nothing to
position-bias); pair-level choices were judged twice with A/B swapped, and
only order-consistent verdicts count — a tie against a definite winner is
disagreement, and a missing verdict is missing data, never a tie. Malformed
judge output is counted, not repaired (Sol: 0 of ~430 calls; Luna: 1). Human
annotation is deferred to future work; the coding sheets keep a human-fillable
format so per-code agreement against a human rater can be added later.

### 5.2 Results

**P1 — the failing trace does not conclude.** On the 23 BF16-vs-IQ2_M
discordant pairs (Sol; Luna reproduces every count within ±1–3):

| code (failing / passing side) | failing | passing |
|---|---|---|
| abandoned mid-reasoning | **17/23** | 3/23 |
| answer implements reasoning's conclusion | 6/23 | 21/23 |
| answer channel disciplined | 7/23 | 20/23 |
| first error is algorithmic | 12/23 | 12/23 |
| plan stated | 20/23 | 23/23 |
| last self-correction lands | 8/23 | 21/23 |

The modal failing trace states a plan, chooses a defensible algorithm, then
reasons — at length, with self-corrections that stop landing — until the
output budget terminates it mid-derivation; the answer channel, never having
received a conclusion, emits code that does not implement one. Within the
sampled pairs the *median* IQ2_M completion is 126,976 tokens — exactly the
output cap — against a BF16 median of 58k.

**P2 — competence codes are flat.** Algorithm-choice errors are identical on
both sides (12/23 vs 12/23); plan quality is indistinguishable. The 2-bit
model does not become a worse programmer; it becomes unable to judge how much
reasoning a problem needs and to stop while a conclusion can still be
committed. The one competence-adjacent asymmetry — corrections that stop
landing (8/23 vs 21/23) — reads as truncation of the final correction,
consistent with abandonment rather than with wrong reasoning.

**P3 — the judges manufacture nothing.** On the four null comparisons
(Q8_0/Q4_K_M/Q3_K_M/IQ3_XS), abandonment is symmetric (6/38 failing vs 7/38
passing) and the pair-level forced choices are coin-flips (reference win-rates
0.25–0.75, all p ≥ 0.29, with frequent order-inconsistency where traces are
genuinely comparable). Against that flat background, BF16 wins *better
calibrated* **19–0** (exact binomial p < 10⁻⁴) and *stronger reasoning* 21–1
on IQ2_M discordant pairs.

**The control-pair result.** On IQ2_M pairs where **both** rungs passed, Sol
still awards BF16 *stronger reasoning* 8–0 (p = 0.0078). The miscalibration
is visible to a blind judge in the trace itself, even when the final answer
is correct — outcome-level metrics underestimate the degradation.

### 5.3 Reliability

Judge–judge agreement is strongest exactly where the claim rests: abandonment
κ = 0.90 (97% raw agreement), plan-followed κ = 0.84, answer discipline
κ = 0.76, answer-matches κ = 0.62. It degrades on deep-verification codes
(first-error kind κ = 0.37; first-error position MAD 0.17 of trace length),
which we therefore do not lean on. Two codes failed honestly and are excluded:
*rumination* saturates at this difficulty (both judges code it on every trace,
both sides — the definition does not discriminate), and *self-correction
counts* diverge wildly on 100k-token traces (MAD ≈ 206). We report these as
rubric findings: count-based and fine-position codes do not survive traces of
this length; binary structural codes do.

### 5.4 The agent-side mechanism: dithering without damage

If §5.2's abandonment is a property of the *model* (miscalibrated effort)
rather than of the benchmark (a token cap), it should reappear wherever the
model works — reshaped by the setting. Agent turns are short (median ~250
generated tokens), so there is no cap to abandon against; the prediction is
that over-production surfaces in the action stream instead. We repeated the
§5.1 methodology on the SWE-bench board's trajectories: a pre-registered
rubric (fixed before any judging), 59 blinded pairs — all 30 both-resolved
BF16-vs-IQ2_M pairs as the main set (the board is null on outcomes, so the
question is whether the *process* separates when outcomes are equal), the 8
discordant and 6 both-failed pairs for completeness, and 15 both-resolved
BF16-vs-Q4_K_M pairs as the specificity control — judged by the same two
independent models, pair choices twice with A/B swapped, order-consistent
verdicts only.

Three registered predictions; one failed, and we report it first. **P1
(identifiability) fails**: forced to name the quantized side, the annotator
of record was right 16/23 (p = 0.093) and the second rater 15/27 (p = 0.70)
— direction consistent, but a blind judge cannot reliably *identify* a 2-bit
trajectory. **P2 (competence flat) holds**: engineering codes saturate on
both sides (approach-correct 30/30 vs 28/30; edit-minimality and
verification identical), and "whose change would you rather merge" is
coin-flip-compatible for both judges. **P3 (specificity) holds**: on the
Q4_K_M control, identification is at chance and no process code separates.
The registered *efficiency* choice is where the signal lives, and it
replicates across judges: blinded and order-consistent, BF16 is judged the
more efficient trajectory **21–5 (p = 0.0025)** by the annotator of record
and **19–7 (p = 0.029)** by the second rater on the target pairs, with the
control comparison null for both (10–4, p = 0.18; 7–4, p = 0.55) — matching
the telemetry's +58% low-content actions. Judge agreement is again strongest
on the saturated engineering codes (κ 0.81–0.96) and moderate on the process
codes that carry the story (dithering 0.53, redundant-reads 0.57).

The synthesis: one mechanism, two expressions. Where output is one long
uninterrupted derivation, 2-bit over-production runs into the cap and the
trace *abandons*; where output is many short feedback-corrected turns, it
*dithers* — same outcomes, ~1.5x the motion. The agent loop's ground-truth
feedback (run the tests, read the error, retry) is what converts a
catastrophic single-shot failure mode into a latency-and-cost tax.

### 5.5 Exemplars and reproducibility

Appendix exemplars are selected by pre-registered rule, not curation: IQ2_M
discordant pairs whose failing side was coded abandoned with a
non-implementing answer, in pack (hash) order — the *modal* pattern
(`reports/trace_exemplars.md`: pairs `0b28e8529b` = `livecodebench-abc391_d`
and `1a696befc2`).
The full pipeline — pack construction from the run directories, judging,
analysis — regenerates from one command; the judge verdict logs, the only
non-regenerable artifact (an external non-deterministic API), are committed
and sha256-anchored in the paper manifest.

**Limitations.** The judges, while independent of the ladder, share
architecture-era biases and may prefer conventionally-shaped reasoning; human
validation is future work (the sheets are format-compatible). Clipping for
judge context makes position codes approximate. In the agent pack (§5.4),
trajectory length is inherently visible to the judge — it is part of the
process under judgment — so identifiability and efficiency verdicts cannot be
blinded to it; the null-rung specificity control (P3) is what separates a
2-bit signature from generic length preference. The mechanism is established
on LiveCodeBench-hard items and SWE-bench Lite trajectories for one model
family and one quantization family (GGUF i-quants/K-quants); we do not claim
it for other schemes.

## 6. What this means in practice, and what remains open

**Deployment guidance.** For the task families measured here, 3-bit
quantization is free: a 13.5 GB IQ3_XS file behaves like the 51 GB BF16
original on code, tool calling, and agentic repair — and specifically
dominates the larger Q3_K_M, so choose by scheme, not size. At 2 bits the
picture splits by task shape. For *agentic* work with feedback loops, 2-bit
held outcome parity on real SWE-bench instances at a discriminating
difficulty — the cost is a process tax (~1.5x the steps, ~2x the step-limit
exhaustions), i.e. latency and compute, not correctness, at ≤75-call
horizons. For *long single-shot reasoning*, the risk is a specific failure
mode: the model over-reasons and abandons. Two properties make that mode
operationally nasty: it does not announce itself in output format (tool
calls stay valid, easy tasks stay solved), and it is not fixable by budget —
2.5x thinking budget recovered nothing (p = 0.61, 64% still at ceiling). If
2-bit deployment is unavoidable, the tells to monitor are cheap and
process-level, not accuracy-level: the at-budget/abandoned-trace rate on a
hard held-out slice for single-shot use, and the steps-per-solved-task ratio
for agents.

**Evaluation guidance.** Hold sampling, output, and thinking budgets
identical across rungs or the comparison measures the harness (§4.5); demand
demonstrated headroom from any benchmark used to claim losslessness; pair the
statistics per item; and report at-budget rates next to accuracy, because
equal budgets are not equal constraints across rungs.

**Open.** The sharpest remaining question is the horizon at which dithering
starts to bind: 17 of 60 IQ2_M SWE-bench instances were censored by the
75-call limit (vs 9 for BF16), so raising the limit — or harder, longer
cross-file work — is where an outcome gap would first appear; our 60-instance
board bounds the effect below ~15 points at this horizon but cannot exclude a
smaller one (the full 300-instance board would tighten this). More seeds
would tighten the 6–15-point LiveCodeBench range the same way the replication
opened it. Also untested: KV-cache quantization, other quantization families
(AWQ, MLX, FP8), and direct fidelity measurement (teacher-forced divergence)
connecting the token-level damage profile to the miscalibration behavior.

## 7. Conclusion

On a modern 27B reasoning model, weight-only quantization is free far below
where folk wisdom puts the floor — and where it finally frays, it frays in a
way the folk wisdom does not predict. Three bits is indistinguishable from
BF16 across code, tool calling, and agentic work at one fifth the memory.
Two bits holds outcome parity on real SWE-bench repository work at a
difficulty that leaves BF16 at 58%, and its one outcome degradation — hard
long-form reasoning — is seed-sensitive in size but seed-invariant in cause.
That cause is not a competence failure at all: blind judges, pre-registered
predictions, and paired traces agree that the 2-bit model plans and chooses
algorithms like its full-precision parent; what changes is that it produces
more — reasoning past every useful stopping point until a cap forces
abandonment when the output is one long derivation, and dithering through
half again as many actions when the output is a feedback-corrected
trajectory. What quantization damages last, it turns out, is not knowledge
or skill but *the calibration of effort* — a finding that outcome-level
benchmarks systematically underestimate (blind judges prefer full-precision
traces and trajectories even when both rungs succeed), and one we could only
see by reading, with discipline, what the model actually wrote and did.

## References

- Chen, X., et al. (2024). Do NOT Think That Much for 2+3=? On the
  Overthinking of o1-Like LLMs. arXiv:2412.21187.
- Dutta, A., Krishnan, S., Kwatra, N., Ramjee, R. (2024). Accuracy is Not
  All You Need. NeurIPS 2024. arXiv:2407.09141.
- Frantar, E., Ashkboos, S., Hoefler, T., Alistarh, D. (2023). GPTQ:
  Accurate Post-Training Quantization for Generative Pre-trained
  Transformers. ICLR 2023. arXiv:2210.17323.
- Gerganov, G., et al. (2023–). llama.cpp: LLM inference in C/C++.
  https://github.com/ggml-org/llama.cpp (K-quant and importance-matrix
  i-quant schemes as implemented therein).
- Jain, N., Han, K., Gu, A., Li, W.-D., Yan, F., Zhang, T., Wang, S.,
  Solar-Lezama, A., Sen, K., Stoica, I. (2025). LiveCodeBench: Holistic and
  Contamination-Free Evaluation of Large Language Models for Code. ICLR
  2025. arXiv:2403.07974.
- Jaiswal, A., Gan, Z., Du, X., Zhang, B., Wang, Z., Yang, Y. (2024).
  Compressing LLMs: The Truth is Rarely Pure and Never Simple. ICLR 2024.
  arXiv:2310.01382.
- Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O.,
  Narasimhan, K. (2024). SWE-bench: Can Language Models Resolve Real-World
  GitHub Issues? ICLR 2024. arXiv:2310.06770.
- Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G.,
  Dang, X., Gan, C., Han, S. (2024). AWQ: Activation-aware Weight
  Quantization for LLM Compression and Acceleration. MLSys 2024.
  arXiv:2306.00978.
- Liu, J., Xia, C. S., Wang, Y., Zhang, L. (2023). Is Your Code Generated by
  ChatGPT Really Correct? Rigorous Evaluation of Large Language Models for
  Code Generation. NeurIPS 2023. arXiv:2305.01210.
- Panickssery, A., Bowman, S. R., Feng, S. (2024). LLM Evaluators Recognize
  and Favor Their Own Generations. NeurIPS 2024. arXiv:2404.13076.
- Patil, S. G., Mao, H., Ji, C. C.-J., Yan, F., Suresh, V., Stoica, I.,
  Gonzalez, J. E. (2025). The Berkeley Function Calling Leaderboard (BFCL):
  From Tool Use to Agentic Evaluation of Large Language Models. ICML 2025.
- Sui, Y., et al. (2025). Stop Overthinking: A Survey on Efficient Reasoning
  for Large Language Models. arXiv:2503.16419.
- Wang, P., Li, L., Chen, L., Cai, Z., Zhu, D., Lin, B., Cao, Y., Liu, Q.,
  Liu, T., Sui, Z. (2024). Large Language Models are not Fair Evaluators.
  ACL 2024. arXiv:2305.17926.
- Wang, Y., et al. (2025). Thoughts Are All Over the Place: On the
  Underthinking of o1-Like LLMs. arXiv:2501.18585.
- Yang, J., Jimenez, C. E., Wettig, A., Lieret, K., Yao, S., Narasimhan,
  K. R., Press, O. (2024). SWE-agent: Agent-Computer Interfaces Enable
  Automated Software Engineering. NeurIPS 2024. arXiv:2405.15793.
  (mini-SWE-agent: https://github.com/SWE-agent/mini-swe-agent.)
- Zheng, L., Chiang, W.-L., Sheng, Y., et al. (2023). Judging
  LLM-as-a-Judge with MT-Bench and Chatbot Arena. NeurIPS 2023 Datasets and
  Benchmarks. arXiv:2306.05685.

---

*Draft history: created 2026-08-17 (§5 complete; §§1–4, 6–7 skeleton); all
remaining sections written same day. Revised 2026-08-19: SWE-bench Lite
board (§4.3), seed replication and the softened LiveCodeBench claim (§4.1,
§4.5), agent-trajectory judge analysis (§5.4), citations filled with a References section. Tables and
every quantitative claim regenerate via
`scripts/evaluations/paper_pack.py`.*
