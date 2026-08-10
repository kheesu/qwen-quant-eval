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
- [2026-08-10](journal/2026-08-10.md) — **the ladder result**: BF16 ≈ Q8_0 ≈ Q4_K_M on code (all 9 pairwise tests null); answer-channel loops found; CoT inflation absent

## Status at last update (2026-08-10)
- **First quantization result is in.** Qwen3.6-27B is lossless on code down to
  Q4_K_M — 27 cells, all nine pairwise sign tests null, 90–99% item-level
  concordance. Resolution is ~±3 items (~2 points); a smaller effect would be
  invisible at these n.
- For scale: measurement artifacts moved MBPP+ 47 points this week (0.416 →
  0.885); the precision effect across the whole ladder is 0–1 points. The
  methodology was ~20x the size of the thing being measured.
- Open lead: **loops in the answer channel** (BF16 0, Q8 2, Q4 2) — the same
  repetition pathology as the July reasoning loops, in the one channel a
  thinking budget cannot bound. Contaminates the only comparison that looked
  interesting (BF16 vs Q8 on LiveCodeBench).
- Next: extend the ladder down (Q3/IQ3/IQ2) to find where losslessness stops.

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
