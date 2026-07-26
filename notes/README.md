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

## Status at last update (2026-07-23)
- Harness runs end-to-end on real hardware (8× RTX PRO 6000 Blackwell box); first
  real model (Qwen3.6-27B BF16 GGUF) loaded and evaluated on GPU 2.
- Active tuning: request concurrency + output/context sizing for the reasoning
  model (see 2026-07-23).
- **Uncommitted**: the autonomy + concurrency work is validated but not yet
  committed (see the 2026-07-23 entry's "Open / next" section).
