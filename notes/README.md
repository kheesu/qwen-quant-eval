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

## Status at last update (2026-08-11)
- **Six-rung ladder complete, 51 GB → 11.1 GB, 81 cells.** Qwen3.6-27B is
  lossless on code down to **3 bits**; **IQ2_M (2-bit) breaks** — 0.7768 vs
  BF16's 0.9286 on LiveCodeBench, losing to all five higher rungs at p < 0.005.
  Everything above 2 bits is mutually indistinguishable.
- **The benchmark decided the answer.** HumanEval+ scored IQ2_M 0.9509 —
  identical to Q8 — and would have licensed "2-bit is lossless". Only the
  unsaturated benchmark caught it; on LCB, 52 of 112 items were solved
  identically by every rung and carried zero information.
- **Mechanism: 2 bits destroys reasoning calibration**, not code quality. IQ2_M
  reasons 1/4 as long as BF16 on MBPP+ and 3x as long on LCB, hits the thinking
  budget on 70% of LCB items (others 4–9%), and produces 18 answer-channel loops
  (others 0–2). It is also the second most expensive rung to run despite being
  the smallest.
- Scheme matters as much as bit-width: IQ3_XS (13.5 GB) ≥ Q3_K_M (14.8 GB) on
  both discriminating benchmarks. Do not index the ladder by file size.
- **Tool calling shows no degradation at any bit-width, including 2** (BFCL v4,
  316-item subset, six rungs, all paired tests null). So the 2-bit break is
  specific to sustaining a long chain of thought, NOT to producing structured
  output — which rules out format adherence as the explanation for the sub-Q4
  anecdotes.
- Untested and now the *only* remaining explanation for those anecdotes:
  multi-turn agentic use. `mini_swe.py` has never run against real weights.

## Status at 2026-08-03
- Q8_0 has a full-coverage coding board at a 128k output budget. LiveCodeBench
  0.848 pass@1 against Qwen's published 0.839 is the control that validates the
  datasets, sandbox, and scoring.
- Two measurement artifacts found and fixed, in order: the **output budget**
  (32k truncated 52–59% of code items, every truncated item scoring 0) and then
  the **sampler** (greedy decoding looped; MBPP+ 0.416 → 0.649 on the card's
  coding preset). Both were larger than any plausible quantization effect.
- Working tree is clean and 394 tests pass.
- Next: re-run HumanEval+/LiveCodeBench under the preset so the board shares one
  sampler, then `reasoning_budget_tokens`, then the BF16 baseline and the actual
  quantization ladder (see the 2026-08-03 entry's "Open / next").
