# Project notes / journal

A day-by-day working journal for the Qwen3.6-27B quantization evaluation
harness. Each `journal/YYYY-MM-DD.md` records what was done that day, why, key
decisions, findings, and open questions — enough that anyone (including future
us) can pick up the thread.

## Convention
- One file per working day: `journal/YYYY-MM-DD.md`.
- Newest day is the live one; append as you go.
- Anchor claims to something verifiable where possible (commit hash, run dir,
  file path, measured number).
- Record **decisions and their rationale**, not just what changed — the "why"
  is the part that's expensive to reconstruct later.

## Index
- [2026-07-17](journal/2026-07-17.md) — repo bootstrap (README, license)
- [2026-07-18](journal/2026-07-18.md) — Stage 1 infrastructure (W1–W9)
- [2026-07-19](journal/2026-07-19.md) — benchmark evaluators, pipeline README, DGX GPU-provenance fix
- [2026-07-22](journal/2026-07-22.md) — model-root default, Unsloth BF16 GGUF manifests
- [2026-07-23](journal/2026-07-23.md) — sweep wiring, converters, autonomy, first real BF16 run + concurrency tuning; Q8 screening results (24–25th)
- [2026-07-26](journal/2026-07-26.md) — coding-focused target (AIME excluded), LiveCodeBench prepared, Q8 code results
- [2026-08-03](journal/2026-08-03.md) — full-coverage 128k code board, greedy decoding identified as the MBPP+ artifact, official sampling preset adopted (covers 08-01 → 08-04)
- [2026-08-09](journal/2026-08-09.md) — ladder prerequisites: per-benchmark thinking budgets, override guards, BF16/Q4 brought on-condition, Q4 downloaded; campaign launched
- [2026-08-10](journal/2026-08-10.md) — BF16 ≈ Q8_0 ≈ Q4_K_M on code (all 9 pairwise tests null); answer-channel loops found; CoT inflation absent
- [2026-08-11](journal/2026-08-11.md) — **the ladder breaks at 2 bits**: lossless to 3 bits, IQ2_M fails on LiveCodeBench (p<0.005 vs all five higher rungs); mechanism is reasoning miscalibration; BFCL prepared and running
- [2026-08-12](journal/2026-08-12.md) — **tool calling: no degradation at any bit-width, including 2**. The 2-bit break is specific to long-horizon reasoning, not structured output
- [2026-08-15](journal/2026-08-15.md) — **the agent harness runs at last**: Stage 0 of the multi-turn work, six bugs and one safety hole; agent runs still unscored (covers 08-13 → 08-15)

## Where things stand (2026-08-15)

Read this section, then the three entries it links. That is enough to resume.

### The result
Qwen3.6-27B, GGUF on llama.cpp, evaluated on code and tool calling:

| Rung | HumanEval+ | MBPP+ | LiveCodeBench | BFCL (AST) | size |
|---|---|---|---|---|---|
| BF16 | 0.9568 | 0.8725 | 0.9286 | 0.842 | 51 GB |
| Q8_0 | 0.9509 | 0.8851 | 0.8929 | 0.842 | 27 GB |
| Q4_K_M | 0.9503 | 0.8859 | 0.9196 | 0.842 | 18 GB |
| Q3_K_M | 0.9506 | 0.8523 | 0.8929 | 0.875 | 14.8 GB |
| IQ3_XS | 0.9506 | 0.8658 | 0.9375 | 0.846 | 13.5 GB |
| IQ2_M | 0.9509 | 0.8446 | **0.7768** | 0.871 | 11.1 GB |

**Lossless on code down to 3 bits. Breaks at 2** — and only on LiveCodeBench,
where IQ2_M loses to all five higher rungs at p < 0.005. Every other pairwise
comparison in the project is null.

Three things a newcomer should not have to rediscover:
1. **The benchmark decided the answer.** HumanEval+ scored IQ2_M identically to
   Q8 and would have licensed "2-bit is lossless". Saturated benchmarks do not
   merely lack resolution — they can affirmatively mislead. On LCB, 52 of 112
   items were solved identically by every rung.
2. **The mechanism is reasoning *calibration*, not code quality.** IQ2_M reasons
   1/4 as long as BF16 on MBPP+ and 3x as long on LCB. More budget does not fix
   it: at 2.5x it recovered nothing significant (p = 0.61) and still hit the
   ceiling on 64% of items.
3. **Scheme matters as much as bit-width.** IQ3_XS (13.5 GB) ≥ Q3_K_M (14.8 GB)
   on both discriminating benchmarks. Do not index the ladder by file size.

**Measurement artifacts have been ~20x larger than the effect being measured.**
MBPP+ moved 47 points (0.416 → 0.885) from fixing output budget, sampler, and
thinking budget — none of which were about precision.

### The open question
"Anything below Q4 is unusable for agentic coding" is **not contradicted** by
any of this. Tool calling is clean at every bit-width, so format adherence is
ruled out. That leaves **multi-turn compounding**: a 4-point per-step gap
becomes ~4x over 30 steps. The agent harness now runs (2026-08-15) but
**produces no score** — see that entry's BLOCKER section. This is the single
highest-value piece of unfinished work.

### Recurring failure shape — read this before trusting any number
Four times now, a silent misconfiguration has produced plausible zeros:
`max_output_tokens: 2048` on LiveCodeBench; `generation_overrides` outranking
the experiment; the BFCL probe pooled with ladder cells because it matched a
glob; `agent run` scoring every task as failed against a dead engine. Identify
runs by the **condition they ran under** (see
`scripts/evaluations/bfcl_ladder_table.py`), never by name or path.

And: **a single third moves a rung 3–4 points; a category slice moves 10.**
BF16's own thirds ran 0.815/0.846/0.865 on identical settings. Five separate
premature calls were made in this project from single cells. Nothing below the
pooled result is worth reading.

### Untested (largest first)
- **Multi-turn agentic** — harness works, unscored. The only remaining
  explanation for the sub-Q4 anecdotes.
- **Repeated seeds** — `repetitions.count` has been 1 for all 115 runs. The
  sampler is stochastic; this is the cheapest way to fix the ±3-item resolution
  ceiling that made most comparisons null.
- **KV-cache quantization** (`f16_f16` only) and **MTP** (always false). Nine
  sweep configs exist in `configs/sweeps/`; none has ever run.
- **17 of 23 registered checkpoints have no weights** — FP8, AWQ, AutoRound,
  NVFP4, the whole MLX family, Q6_K/Q5_K_M/IQ4_XS, both MTP variants. Only
  llama.cpp has ever been used as an engine.
- **RULER / LongBench-v2** (long context — adjacent to the 2-bit failure),
  **ProcessBench** (reasoning-step correctness — targets the mechanism found),
  **JSONSchemaBench** (unprepared).
- **The W5 fidelity path** (perplexity, teacher-forced divergence) has never run
  on real weights. It would measure quantization damage directly rather than
  through downstream accuracy.

### Environment gotchas
- **Docker is present but not usable** (daemon/permissions). Blocks
  SWE-bench-lite and any containerised `code_execution` sandbox.
- **No Hub dataset has ever been reproducibly pinned.** The revisions in
  `configs/benchmarks/*.yaml` pin the *tool* that defines each benchmark
  (lm-evaluation-harness, evalplus), not the dataset repo; all nine 404 on the
  Hub. Fixing it needs a separate `data_revision` field, and re-preparing could
  change contents and invalidate comparability with the 115 runs on disk.
- GPUs 6/7 are frequently occupied by another user. `gpu_sentry.sh` +
  `audit_gpu_isolation.py --sentry <log> --gpus 0,1,2,3,4,5` records
  co-residency; scope it or it reports GPUs you never used.
