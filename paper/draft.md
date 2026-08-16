# How Low Can You Go? Quantization of a 27B Coding Model Is Free Until It Isn't — and When It Isn't, It's Abandonment

**Workshop paper draft.** Every number in this draft regenerates from
`uv run python scripts/evaluations/paper_pack.py` (see
`reports/paper_manifest.json` for the run ids behind each cell; the judge raw
logs behind §5 are committed, anchored by sha256 in the manifest). Sections
marked TODO are skeletons; §5 is complete.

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

## 1. Introduction (TODO)

- Practical question: what is the cheapest rung that is safe for coding work?
- Claim structure: free to 3 bits everywhere measured; at 2 bits the failure
  is difficulty-gated and mechanism-specific (abandonment), not uniform decay.
- Contributions: (i) six-rung paired ladder with McNemar + Holm across three
  task families; (ii) the 2-bit break and its difficulty-gating; (iii) the
  blinded pre-registered trace methodology and the abandonment mechanism (§5);
  (iv) methods lessons — measurement artifacts ~20x the effect; saturated
  benchmarks mislead; scheme ≥ bit-width (IQ3_XS ≥ Q3_K_M at smaller size).

## 2. Related work (TODO)

Quantization evaluation (perplexity vs task-based); LLM-as-judge validity;
reasoning-budget/overthinking literature.

## 3. Setup (TODO — extract from `reports/methods_appendix.md`)

Qwen3.6-27B, GGUF on llama.cpp CUDA; six rungs BF16/Q8_0/Q4_K_M/Q3_K_M/
IQ3_XS/IQ2_M; official sampling preset (T=0.6, top-p 0.95, top-k 20); per-
benchmark thinking budgets held identical across rungs; frozen subset thirds;
strict pass@1, paired exact McNemar with Holm correction within benchmark;
condition-based run selection. Agent harness: mini-SWE-agent over 20
self-validating repo tasks, validator executed in-sandbox.

## 4. Results: the ladder (TODO — tables regenerate; prose to write)

| Rung | HumanEval+ | MBPP+ | LiveCodeBench | BFCL (AST) | Agent (20) | size |
|---|---|---|---|---|---|---|
| BF16 | 0.9568 | 0.8725 | 0.9286 | 0.842 | 20/20 | 51 GB |
| Q8_0 | 0.9509 | 0.8851 | 0.8929 | 0.842 | 20/20 | 27 GB |
| Q4_K_M | 0.9503 | 0.8859 | 0.9196 | 0.842 | 20/20 | 18 GB |
| Q3_K_M | 0.9506 | 0.8523 | 0.8929 | 0.875 | 20/20 | 14.8 GB |
| IQ3_XS | 0.9506 | 0.8658 | 0.9375 | 0.846 | 20/20 | 13.5 GB |
| IQ2_M | 0.9509 | 0.8446 | **0.7768** | 0.871 | 20/20 | 11.1 GB |

- 4.1 Code: every pairwise comparison null except IQ2_M on LiveCodeBench
  (loses to all five higher rungs, p < 0.005 Holm-corrected).
- 4.2 Tool calling: clean at every bit-width including 2 — format adherence
  is not the failure mode.
- 4.3 Agents (≤15 steps): saturated at 120/120; licenses "no catastrophic
  break at this horizon", nothing stronger. Per-step reasoning length at
  2 bits indistinguishable from BF16 here — the miscalibration of §5 is
  difficulty-gated, not universal.
- 4.4 Scheme vs size: IQ3_XS (13.5 GB) ≥ Q3_K_M (14.8 GB) on both
  discriminating benchmarks — do not index the ladder by file size.
- 4.5 Saturation as an affirmative hazard: HumanEval+ scores IQ2_M at BF16
  parity (0.9509 vs 0.9568); 52/112 LCB items solved identically by every
  rung. A saturated benchmark does not merely lack resolution; it licenses
  the wrong conclusion.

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

## 6. What this means in practice (TODO)

- Deploy at 3–4 bits freely for the measured task families; IQ3_XS
  specifically dominates Q3_K_M.
- 2-bit is not "worse at coding" — it is unsafe on *hard long-reasoning*
  tasks specifically, and raising the thinking budget does not fix it
  (2.5x budget: p = 0.61 recovery, 64% still at ceiling).
- Saturated benchmarks license false losslessness claims; resolution must be
  demonstrated, not assumed.
- Untested: real-horizon (30+ step) agentic compounding; SWE-bench pending
  infrastructure access.

## 7. Conclusion (TODO)

---

*Draft history: created 2026-08-17 (§5 complete; §§1–4, 6–7 skeleton).
Tables and every §5 number regenerate via `scripts/evaluations/paper_pack.py`.*
