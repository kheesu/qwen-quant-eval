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

## Status at last update (2026-08-09)
- **BF16/Q8/Q4 coding ladder running** on GPUs 0–5 (~200 GPU-h, ~2 days). All
  three precisions on one condition: card sampling preset, 126,976 output
  budget, and a per-benchmark thinking budget held constant across quants.
- Three prior measurement artifacts are now controlled rather than discovered
  after the fact: output budget, sampler, and thinking budget. The pattern each
  time was a setting that silently outranked the intended one — hence the
  `generation_overrides` guards added on 08-09.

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
