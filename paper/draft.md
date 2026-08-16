# How Low Can You Go? Quantization of a 27B Coding Model Is Free Until It Isn't — and When It Isn't, It's Abandonment

**Workshop paper draft.** Every number in this draft regenerates from
`uv run python scripts/evaluations/paper_pack.py` (see
`reports/paper_manifest.json` for the run ids behind each cell; the judge raw
logs behind §5 are committed, anchored by sha256 in the manifest). Citations
are `[TODO cite]` placeholders pending reference collection.

## Abstract (draft)

We evaluate GGUF weight-only quantization of Qwen3.6-27B on llama.cpp across
six bit-widths (BF16 → IQ2_M) on code generation (HumanEval+, MBPP+,
LiveCodeBench), tool calling (BFCL AST), and short-horizon agentic repair
tasks. Quantization is lossless within our resolution down to 3 bits on every
task family, including 2-bit tool calling and 2-bit agentic repair at ≤15-step
horizons. The single failure is 2-bit on hard competitive programming
(LiveCodeBench: 0.777 vs 0.929 for BF16, p < 0.005 against every higher rung).
Through blinded, pre-registered qualitative analysis of paired reasoning
traces with two independent LLM judges, we show the mechanism is not degraded
coding competence but **reasoning-effort miscalibration ending in
abandonment**: the 2-bit model over-reasons on hard problems until it exhausts
its output budget mid-derivation, and the answer never receives a conclusion.
Competence codes (algorithm choice, plan quality) do not differ between
matched failing and passing traces. We additionally show that measurement
artifacts moved our scores up to ~20x more than precision did, and that
saturated benchmarks affirmatively mislead: HumanEval+ scores 2-bit identical
to BF16 and would have licensed "2-bit is lossless".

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
tool calling (BFCL AST), and multi-turn agentic repair at short horizons
(20 self-validating repository tasks under a mini-SWE-agent harness). All
comparisons are paired at the item level (exact McNemar, Holm-corrected),
with sampling parameters, thinking budgets, and context held identical across
rungs — because, as §4.5 documents, measurement settings moved our scores up
to ~20x more than precision did.

The headline is a dissociation. Quantization is lossless within our
resolution down to 3 bits on *everything* we measured — and at 2 bits it
remains lossless on tool calling, on short-horizon agentic repair, and on
easy-to-moderate code, while failing hard competitive programming
catastrophically (0.777 vs 0.929 — and the only non-null comparisons in the
project are IQ2_M's five losses on that one benchmark). The
failure is therefore neither format breakdown nor uniform capability decay.
Through a blinded, pre-registered qualitative analysis of paired reasoning
traces (§5), we identify the mechanism: **reasoning-effort miscalibration
that ends in abandonment**. The 2-bit model plans as well and picks
algorithms as well as BF16; what it loses is the ability to judge how much
reasoning a problem needs, so on hard problems it reasons until the output
budget kills the trace mid-derivation, and the answer never receives a
conclusion.

Contributions:

1. **A six-rung, three-family quantization ladder with paired statistics**
   (§4): lossless to 3 bits everywhere; a single, difficulty-gated 2-bit
   break; scheme matters as much as bit-width (IQ3_XS dominates Q3_K_M at
   smaller size).
2. **The mechanism** (§5): a blinded, pre-registered trace methodology —
   discordance sampling, two independent LLM judges with order-consistency
   gating, an internal validity control — establishing abandonment, not
   incompetence, with judge agreement strongest exactly on the load-bearing
   code (κ = 0.90).
3. **Methods findings the field can reuse** (§4.5, §5.3): measurement
   artifacts ~20x the effect under study; saturated benchmarks affirmatively
   license false losslessness claims; count-based and fine-position rubric
   codes do not survive 100k-token traces.

## 2. Related work

**Post-training weight quantization.** GPTQ, AWQ, and round-to-nearest
K-quant/i-quant families as implemented in llama.cpp are the de-facto
deployment path for local inference [TODO cite: GPTQ, AWQ, llama.cpp].
Evaluation practice in this literature leans on perplexity or single
benchmark suites reported unpaired; perplexity in particular is known to
compress task-relevant differences [TODO cite]. We evaluate downstream tasks
only, paired per item, and treat perplexity/teacher-forced divergence as
future work.

**Code and agent benchmarks.** EvalPlus provides the hardened HumanEval+/
MBPP+ variants we use; LiveCodeBench provides contamination-aware,
difficulty-stratified competitive programming; BFCL isolates tool-call
structure; SWE-bench-style repository repair motivates our agent harness
[TODO cite: EvalPlus, LiveCodeBench, BFCL, SWE-bench, mini-SWE-agent].
Benchmark saturation is usually discussed as a resolution limit; §4.5 gives a
sharper reading — a saturated benchmark actively licenses the wrong
conclusion about quantization safety.

**LLM-as-judge.** Position bias, self-preference, and order effects are
documented hazards [TODO cite: MT-Bench/judge-bias literature]. Our §5
protocol inherits the standard mitigations (blinding, A/B randomization,
both-order judging with consistency gating) and adds two less common ones:
judges independent of the system under test, and a null-comparison stratum as
an internal validity control — the judge must coin-flip where the paired
statistics say there is nothing to find.

**Reasoning-length pathologies.** Overthinking and under-thinking in
reasoning models — effort miscalibrated to difficulty — is an emerging
literature [TODO cite: overthinking/budget-control work]. Our contribution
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
20 self-validating repository-repair tasks run under mini-SWE-agent with a
15-step limit, validator executed inside the sandbox, budget-exhaustion
recorded separately from task failure.

**Statistics.** Strict pass@1 (an item counts only if every test passes),
pooled over three frozen benchmark thirds — single thirds move a rung by 3–4
points on identical settings, so nothing below the pooled level is
interpreted. Comparisons are exact-binomial McNemar tests on the items both
rungs scored, Holm-corrected within each benchmark family. All cells are
single draws at a fixed seed; the resulting resolution floor (~3 items) is
why we report null results as "no detectable degradation at our resolution"
rather than equivalence.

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

### 4.1 Code: one failing rung on one benchmark; everything else null

Across three benchmarks, the only comparisons that survive Holm correction
all name the same cell: **IQ2_M on LiveCodeBench**, which loses to *all five*
higher rungs at p < 0.005 — including to IQ3_XS, its own quantization family
one rung up. Everything else is null: on HumanEval+ and MBPP+ the six rungs
are statistically indistinguishable, and on LiveCodeBench the five rungs
above 2 bits are indistinguishable from each other.

Two auxiliary measurements say the 2-bit cell is a *floor*, not a
like-for-like score. First, the thinking budget — identical across rungs —
bound on 70% of IQ2_M's LiveCodeBench items against 4–9% for every other
rung: the same allowance is a much harsher constraint on a model that reasons
3x longer. Second, raising the budget does not buy the score back: at 2.5x
budget IQ2_M recovered nothing significant (p = 0.61) and still hit the
ceiling on 64% of items. More room to reason is consumed by more reasoning,
not by more solutions — the first quantitative hint of the mechanism §5
establishes directly. IQ2_M was also the only rung to produce answer-channel
degeneracy at scale (18 looping answers vs 0–2 for every other rung).

### 4.2 Tool calling: clean at every bit-width, including 2

On the BFCL AST slice every rung sits within noise of every other (0.842–
0.875; the numerically best cell belongs to Q3_K_M, which is what null
results look like). Format adherence — emitting syntactically and
semantically well-formed tool calls — survives 2-bit quantization entirely.
This rules out the simplest reading of the folk heuristic: whatever goes
wrong below Q4, it is not that the model stops producing structured output.

### 4.3 Agents at short horizons: saturated, and per-step behavior is normal

All six rungs solved all 20 repository-repair tasks (120/120), with zero
budget exhaustion, zero harness errors, and zero answer loops; total cost
0.86 GPU-hours. Median solve is 8 steps; the only trace of 2-bit degradation
is a slight step-count tail (max 15 vs 13). Two readings are required, and
both matter. First, the folk claim "below Q4 is unusable for agentic coding"
finds **no support at this horizon**: per-step reasoning length at 2 bits
(median 58 / p99 367 tokens) is indistinguishable from BF16 (78 / 382) — the
miscalibration of §5 is *difficulty-gated*, absent on tasks whose steps are
easy. Second, this board is saturated, and by §4.5's own lesson it licenses
"no catastrophic break at ≤15 steps on stdlib-level tasks" and nothing
stronger. Compounding over 30+ steps on genuinely hard tasks remains open
(§6).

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
difference; it manufactures evidence of equivalence.

## 5. The 2-bit failure mechanism: abandonment, not incompetence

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

### 5.4 Exemplars and reproducibility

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
judge context makes position codes approximate. The mechanism is established
on LiveCodeBench-hard items for one model family and one quantization family
(GGUF i-quants/K-quants); we do not claim it for other schemes.

## 6. What this means in practice, and what remains open

**Deployment guidance.** For the task families measured here, 3-bit
quantization is free: a 13.5 GB IQ3_XS file behaves like the 51 GB BF16
original on code, tool calling, and short-horizon agentic repair — and
specifically dominates the larger Q3_K_M, so choose by scheme, not size. At
2 bits the risk is not "worse code" but a specific failure mode on hard
long-reasoning tasks: the model over-reasons and abandons. Two properties
make this operationally nasty: it does not announce itself in output format
(tool calls stay valid, easy tasks stay solved), and it is not fixable by
budget — 2.5x thinking budget recovered nothing (p = 0.61, 64% still at
ceiling). If 2-bit deployment is unavoidable, §5 suggests the tell to monitor
is cheap: the at-budget rate and abandoned-trace rate on a hard held-out
slice, not average accuracy.

**Evaluation guidance.** Hold sampling, output, and thinking budgets
identical across rungs or the comparison measures the harness (§4.5); demand
demonstrated headroom from any benchmark used to claim losslessness; pair the
statistics per item; and report at-budget rates next to accuracy, because
equal budgets are not equal constraints across rungs.

**Open.** The strongest untested reading of the folk heuristic is multi-turn
compounding at real horizons — 30+ steps on genuinely hard, cross-file work —
where a small per-step miscalibration could compound; our short-horizon board
is saturated and cannot discriminate it (SWE-bench-class evaluation is
pending infrastructure access). Also untested: repeated-seed resolution below
the ~3-item floor (the cheapest way to tighten our nulls), KV-cache
quantization, other quantization families (AWQ, MLX, FP8), and direct
fidelity measurement (teacher-forced divergence) connecting the token-level
damage profile to the abandonment behavior.

## 7. Conclusion

On a modern 27B reasoning model, weight-only quantization is free far below
where folk wisdom puts the floor — and where it finally breaks, it breaks in
a way the folk wisdom does not predict. Three bits is indistinguishable from
BF16 across code, tool calling, and short-horizon agentic work at one fifth
the memory. The 2-bit failure is confined to hard long-form reasoning, and it
is not a competence failure at all: blind judges, pre-registered predictions,
and paired traces agree that the 2-bit model plans and chooses algorithms
like its full-precision parent, then reasons past every useful stopping point
and abandons. What quantization damages last, it turns out, is not knowledge
or skill but *judgment about when to stop* — a finding that outcome-level
benchmarks systematically underestimate (blind judges prefer full-precision
traces even when both rungs pass), and one we could only see by reading, with
discipline, what the model actually wrote.

---

*Draft history: created 2026-08-17 (§5 complete; §§1–4, 6–7 skeleton); all
remaining sections written same day — full prose draft, citations pending.
Tables and every quantitative claim regenerate via
`scripts/evaluations/paper_pack.py`.*
