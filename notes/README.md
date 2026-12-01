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
- **[HANDOFF 2026-12-01](handoff-2026-12-01.md)** — current state, what to do first (push 6 commits, archive ~196 MB of run data), host gotchas (this is NOT sirius; `uv` lives in `~/.local/bin`), the design decisions not to re-litigate, and the mistakes made that day
- [2026-12-01](journal/2026-12-01.md) — **Experiment 2: the commit nudge end to end.** 3 seeds x shard_00 through the nudge harness, 9.4 h on 3 GPUs. Delay clock (first gold view -> first gold edit) KM RMST **-3.96 steps [-6.15, -1.78] p < 0.0001**; paired resolve **+8.7 pp, exact McNemar p = 0.0146** (83/149 vs 70/149; the BF16 board is 79/150, so nudged IQ2_M lands above it). Censoring sensitivity: dropping every wall-cut pair leaves +9.0 pp p = 0.0227. The mechanism's three falsifiable predictions all hold — `n_edits`, non-gold patch files and pre-view exploration flat while `first_edit_step` -2.67 and `n_steps` -6.69. Cost: `n_reverts` +0.29 (p = 0.083). Also the **falsifier** (481 far-from-commit probes: the nudge is conditional, not an always-edit bias), prompt variants as a recorded condition, host container limits, and the preflight that found this host is FASTER than the board's
- [2026-11-26](journal/2026-11-26.md) — **the 11-25 conclusion reversed**: edit-anchored re-cut shows both deficits are real (decision +0.0278 [+0.0191, +0.0370] p < 0.0001); the "state not decision" reading was a power failure, not a finding. Reasoning-capture audit **retracts** my own warning that vLLM thinking-length numbers were suspect (99.9% of assistant messages carry reasoning; llama.cpp 100%)
- [2026-11-25](journal/2026-11-25.md) — Experiment 1 state-swap probe built and run (view-anchored). Its state-deficit conclusion was **withdrawn** the next day; read 11-26 before quoting anything here
- [2026-10-22](journal/2026-10-22.md) — luna failure-attribution judge run via OpenRouter (603 calls, $2.77): self-consistent (retest kappa 0.81) but outcome-anchored (blind detection 15/39 fails H4); H1a process share up at IQ2_M 3/3 seeds but Holm 0.12, H1b capability null, H2 and H3 not met; **§6 raised-wall cell folded into the pipeline** (separate log root, board outputs byte-identical, `wall_relaxed.md`), relaxed board IQ2_M < BF16 in seed 42 only (Holm 0.035); cell judged: 10/15 re-run failures the board called runaway are capability failures underneath; **§7 Live MultiLang C step analysis (seed 42 only)**: pipeline takes a board, native C/JS test runners added (Verified byte-identical), IQ2_M repeats the Verified signature on post-release C tasks (+6 steps, gold edit +7.5 steps later, 25 vs 21 step cuts), 60 s tool timeouts hit ~22 % of trajectories at every rung
- [2026-10-21](journal/2026-10-21.md) — Live MultiLang C cell completion launched: 4 rungs × seeds 42/43/44 on GPUs 4,5
- [2026-10-19](journal/2026-10-19.md) — quick post-release cell: SWE-bench-Live MultiLang C, 50 tasks (seeded uniform sample of the 74), one seed, BF16/IQ2_M/Q4_K_M on GPUs 4,5, Verified harness profile unchanged; images pulled (163 GiB), JSONL reader bug fixed, gold validated once (47/50 stable), launched 17:23 UTC
- [2026-10-15](journal/2026-10-15.md) — raised-wall cell complete: BF16 52.7→58.0, Q8 64.0→64.7, Q4_K_M 58.7→60.0, IQ2_M 47.3→49.3 with the wall relaxed; retry-variance caveat (6 of 8 BF16 recoveries finished inside the old hour); 3600 s control proposed
- [2026-10-18](journal/2026-10-18.md) — human calibration pack amended before any annotation: resolved controls one per rung (was first-four-by-hash, no Q8_0); one item swapped, all other sets unchanged, pack re-exported; **two post-release (contamination-controlled) agent cells PREPARED, not launched: SWE-bench-Live MultiLang (334 tasks with created_at > 2026-04-21: rust 77 / c 74 / cpp 65 / cs 52 / java 51 / js 15) and SWE-rebench leaderboard (34, plus a labelled 30-task pre-release April list) — vendored + pinned scoring harnesses (`swe-bench-live`, `swe-rebench` validator kinds), prepare scripts, launcher wrappers, 56 tests; images NOT pulled, gold NOT validated (§ "Post-release cells")**; **Harbor adapter PREPARED, not run (§ "Harbor adapter"): harbor 0.24.0 pinned in infra/harbor, `harbor-mini-swe-agent` harness (same `calls75-wall3600s-tools300` budgets), sampler/seed forwarding proven offline (Harbor's MiniSweAgent command + vendored mini 2.4.5 against a fake endpoint), fail-closed results reader (unscored ≠ 0, step vs wall kept), swe-rebench-07-2026 (111, all post-2026-04-21) and deep-swe-1-1 (113, undated) task sets prepared, oracle run reward 1.0 on one task, launcher dry-run OK; images NOT pulled, no model run**
- [2026-10-14](journal/2026-10-14.md) — wall cuts are runaway single generations (32/37 killed mid-call at 25k–104k tokens); raised-wall sensitivity cell (21600 s, wall-cut tasks only, own seed) launched 09:39, stopped, resumed 09:55 UTC on GPUs 4,5 only (BF16 first, then quants); IQ2_M-on-Ada hardware note; **§6 step-level analysis part A built and run: failure funnel + runaway matcher as code (33/37 in-call, 28 runaways), gold-patch localization, 17 AgentRx-style constraint checks → validation logs; IQ2_M fails via the step limit not wrong patches (+9 steps/instance, gold edit +3–6 steps later, 3/3 seeds), dithering does NOT replicate, capability-type checks flat; outcomes null within every seed**; **§7 part B (luna judge) built: pre-registered rubric `notes/failure_attribution_rubric.md`, blinded pack (266 main / 80 blind / 40 ablation / 36 human), dry-run leak-clean, human pack exported — not run, needs an API key**
- [2026-10-12](journal/2026-10-12.md) — quant rungs complete on shard_00 × 3 seeds; four-rung board (BF16 52.7 / Q8 64.0 / Q4_K_M 58.7 / IQ2_M 47.3 %); GPU audits clean; wall-limit confound flagged, results unsynced
- [2026-10-11](journal/2026-10-11.md) — quant rungs of the final board prepared (Q8_0 / Q4_K_M / IQ2_M configs differing from BF16 only in the model section, by test); launcher takes a rung, fan-out wrapper runs the three in parallel one GPU each; weights downloading; not launched
- [2026-10-09](journal/2026-10-09.md) — **seed 42 of the final Verified board: BF16 28/50 (56%), both adapter fixes held; 9/50 tasks cut by the 3600 s wall mid-call (7k–35k tokens decoded at 13 tok/s) — the wall limit is hardware-dependent, the step limit is not; wall kept fixed across seeds**; **(10-11) all three seeds done: 56/52/50%, mean 52.7% sd 3.1 — the seed spread is the resolution floor on a 50-instance shard**
- [2026-10-08](journal/2026-10-08.md) — **final-run prep on sirius (not launched): SWE-bench Verified fetched+sharded, BF16 final experiment on the official preset (greedy considered, withdrawn), UUID-pinned 2-GPU launcher, 3 seeds (42/43/44) as independent boards; launched on a 10% subset (shard_00 × 3 seeds); **first real run wedged at task 18 — litellm's 600 s default timeout + the backstop orphaning mini (§6), both fixed, run quarantined under runs/invalidated/, relaunched 03:38 UTC**; **finding: no agent cell ever received the sampler — all ran at llama-server defaults (temp 0.8), fixed + `sampler` is now a condition dimension**; Terminal-Bench dropped from scope
- [2026-08-28](journal/2026-08-28.md) — cross-machine results sync: `results` orphan branch + scripts/sync_results.sh (per-run tar.zst; 100 MB blob limit and GPQA-leak constraints)
- [2026-08-21](journal/2026-08-21.md) — NeurIPS conversion (11-page build vs neurips_2026.sty, Times-fallback caveat) + the SWE-board and seed-stability figures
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
- [2026-08-17](journal/2026-08-17.md) — **the trace judges return the mechanism: the 2-bit LCB failure is abandonment under the output cap, not worse algorithms.** Two independent API judges (gpt-5.6-sol annotator of record, luna second rater), P1–P3 all land, κ=0.90 on the load-bearing code, null rungs coin-flip (validity control); judge raw logs force-added as the one non-regenerable artifact; trace section + rule-selected exemplars wired into paper_pack; **paper/draft.md started, §5 (mechanism) complete**, then all sections written. **Docker restored (§6) and SWE-bench Lite stands up (§7–8): pinned data, per-task digest-pinned containers, official-harness scoring, BF16 pilot 3/3 end-to-end**
- [2026-08-19](journal/2026-08-19.md) — **Track A: the LCB outcome break does NOT replicate at significance on seed 43 (6.3 pts, p=0.14, vs 15.2 pts, p=0.0005) while the at-budget mechanism replicates exactly (77/112 at cap); BFCL null reproduces** (§4); **seed becomes a condition dimension; seed-43 replication (Track A) launched on GPUs 0–5**; SWE-bench mechanism first pass from trajectory telemetry: **the 2-bit step surplus is dithering (low-content shell actions, +58%), not error churn — failed-command rate and verification volume identical to BF16**; **Track B (§5): paper pack + draft + citations absorb the SWE board, the replication, and the agent mechanism — submission-ready minus venue formatting**; **blinded agent-trajectory judges ran (§3): P1 (identify-the-quant) fails, P2/P3 hold, and the registered efficiency code replicates across both judges (BF16 more efficient, p=0.0025/0.029, control null)**
- [2026-08-18](journal/2026-08-18.md) — **sizing pilot (§1: BF16 57% on 30 instances), then THE SWE-BENCH LADDER (§2): four rungs in parallel on GPUs 0–5, all pairwise null — no break at 2 bits on real repository work (BF16 58%, IQ2_M 55%), while IQ2_M spends ~1.5x the steps**; eval container-name collision found and fixed, 7/8 unscored cells recovered from archived patches (§3)
- [2026-08-16](journal/2026-08-16.md) — **repo prepped for the paper runs**: agent scoring wired (blocker gone), 20 self-validating tasks, repetitions made real, reporting pipeline committed and validated against the 115 runs; agent runs flow through that pipeline (§8); paper pack — tables, figures, methods appendix, run manifest from one command (§9); BF16 pilot — budget pass-through proven by shortened trace (§10); **the agent ladder ran: 120/120 at every bit-width, saturated; miscalibration is difficulty-gated** (§11); blinded trace-pair packs + pre-registered rubric for the qualitative mechanism section (§12); Docker diagnosis: LDAP group membership, not the daemon (§13); LLM-judge path over the pack — annotator of record for the workshop paper, human coding deferred (§14)

## Where things stand (2026-08-16)

Read this section, then 08-11 (the result), 08-12 (tool calling) and 08-16
(current state of the harness, and what to do next). That is enough to resume.

### The result
Qwen3.6-27B, GGUF on llama.cpp, evaluated on code and tool calling. This table
is **regenerable** as of 08-16 — `scripts/evaluations/code_ladder_table.py` and
`bfcl_ladder_table.py` rebuild it (with p-values and slices) into `reports/`
straight from the runs on disk, and were validated by reproducing every number
below:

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
becomes ~4x over 30 steps.

The agent harness runs (08-15) and **is now scored** (08-16): 20 self-validating
tasks in `datasets/fixtures/agent_repo_tasks/`, validator executed in the
sandbox, budget-exhaustion recorded separately from task-failure. Nothing has
been measured yet.

**The agent ladder ran (08-16 §11), after the pilot (§10) validated the
harness and proved the reasoning budget reaches llama.cpp by shortened
trace.** Result: **120/120 — every rung including IQ2_M solved every task**,
zero budget-exhaustion, zero loops, 0.86 GPU-h total, isolation clean.

Two readings, both required:
- "Anything below Q4 is unusable for agentic coding" gets **no support at
  ≤15-step horizon** on stdlib repo tasks — and the miscalibration mechanism
  is **difficulty-gated**: IQ2_M's per-step reasoning (58 med / 367 p99
  tokens) is indistinguishable from BF16's here, from the same model that
  inflates 3x on hard LiveCodeBench.
- The board is **saturated**, and saturated benchmarks affirmatively mislead
  (the HumanEval+ lesson). This licenses "no catastrophic break at this
  horizon", never "2-bit is fine for agents". Compounding at real horizons
  (30+ steps, hard cross-file work) remains untested — and **SWE-bench Lite
  is now runnable end-to-end (08-17 §7–8)**: pinned task data, per-instance
  digest-pinned containers through the mini-SWE adapter, official-harness
  scoring, BF16 pilot 3/3. What remains is the scale decision (subset vs 300,
  task-level concurrency) before the real ladder.

### Recurring failure shape — read this before trusting any number
Four times now, a silent misconfiguration has produced plausible zeros:
`max_output_tokens: 2048` on LiveCodeBench; `generation_overrides` outranking
the experiment; the BFCL probe pooled with ladder cells because it matched a
glob; `agent run` scoring every task as failed against a dead engine. Identify
runs by the **condition they ran under** — `qeval.analysis.ladder.select_cells`
is the shared implementation — never by name or path. As of 08-16 the thinking
budget and the subset are also `condition_id` dimensions, so a plain
`export long-format` no longer pools a probe with a ladder cell.

And: **a single third moves a rung 3–4 points; a category slice moves 10.**
BF16's own thirds ran 0.815/0.846/0.865 on identical settings. Five separate
premature calls were made in this project from single cells. Nothing below the
pooled result is worth reading.

### Tooling you should use rather than rebuild (as of 08-16)
- `qeval.analysis.ladder` — select runs by condition, pool across thirds,
  binarize to strict pass@1, paired McNemar + Holm. Binarizing is not optional:
  `compare_metric` silently skips McNemar on fractional metrics, which is every
  code benchmark.
- `qeval.analysis.reasoning_length` — median/p99 completion tokens, at-budget
  rate, answer-channel loop detection.
- `scripts/evaluations/{code,bfcl}_ladder_table.py`,
  `reasoning_length_table.py` → `reports/`. All three were validated by
  reproducing the published numbers exactly from the runs on disk.
- `scripts/evaluations/paper_pack.py` — the one command for the paper: the
  tables, the figures, `methods_appendix.md` (extracted from runs, fails loud
  on drift), `paper_manifest.json` (the run_ids behind every cell), and — as
  of 08-17 — `trace_mechanism.md` + `trace_exemplars.md`, replayed from the
  committed judge raw log (judge/second-rater/target pinned in
  `qeval.analysis.paper_pack`). Every number the paper cites should
  regenerate from this command.
- `qeval.analysis.trace_pairs` + `scripts/evaluations/trace_annotation_pack.py`
  — blinded trace-pair packs for qualitative analysis: every McNemar-discordant
  pair plus seeded concordant controls, rung identity held in a separate
  `UNBLIND_KEY.json`. Code against `notes/trace_rubric.md` (pre-registered;
  commit the coding sheet *before* opening the key).
- `qeval.judges.trace_pack` + `scripts/evaluations/judge_trace_pack.py` — the
  LLM-judge path over that pack (annotator of record for the workshop paper;
  human coding is future work, rubric amendments 08-16/17). Preferred judge is
  an independent API model (`--api-style openai`, key via `$OPENAI_API_KEY`);
  BF16-on-llama.cpp is the fallback. Outputs are namespaced per judge model
  (`judge_raw/coding/report.<model>.*`), resumable via the raw log.

### Untested (largest first)
- **Multi-turn agentic at real horizons — now MEASURED (08-18 §2)**: on 60
  stratified SWE-bench Lite instances, BF16 58% / Q4 56% / Q3 52% / IQ2_M
  55%, every pairwise McNemar null. No break at 2 bits on outcomes; IQ2_M
  spends ~1.5x the steps and doubles the step-limit exhaustions — the
  mechanism shows in process telemetry, not outcomes, at a ≤75-call horizon.
  Remaining untested here: longer horizons (raise the call limit), the full
  300-instance board for tighter error bars, and repeated seeds.
- **Repeated seeds** — `repetitions.count` has been 1 for all 115 runs, and
  until 08-16 repeats would have been identical draws anyway (same seed every
  repetition). Now genuinely independent; this is the cheapest way to fix the
  ±3-item resolution ceiling that made most comparisons null.
- **KV-cache quantization** (`f16_f16` only) and **MTP** (always false). Nine
  sweep configs exist in `configs/sweeps/`; none has ever run — and two bugs
  block them: every v2 sweep bases on `smoke.yaml` (mock engine, 128 output
  tokens, greedy), and `sweep run` never applies `generation_overrides`, so a
  cell silently loses its thinking budget.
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
- **Docker works again (2026-08-17): the LDAP `docker` membership was
  restored** (see 08-16 §13 for the diagnosis, 08-17 §6 for the fix).
  One footgun remains: group membership is picked up at *login*, so any
  shell/session started before the fix still gets `permission denied` —
  start a fresh login (or `ssh localhost '...'`) before anything that
  touches docker.
- **Agent runs need `infra/task_validator` synced** (`uv sync --locked`) or
  scoring fails closed. That is deliberate — the alternative is scoring every
  task zero against a missing environment.
- **`ruff format --check` fails on 10 files** that predate this work and are
  untouched by it; `ruff check` and `mypy src` are clean. Two smoke benchmark
  configs (`smoke_exact_match.yaml`, `smoke_fidelity.yaml`) also fail to load,
  likewise pre-existing.
- **No Hub dataset has ever been reproducibly pinned.** The revisions in
  `configs/benchmarks/*.yaml` pin the *tool* that defines each benchmark
  (lm-evaluation-harness, evalplus), not the dataset repo; all nine 404 on the
  Hub. `external_source.data_revision` now exists for this (08-16) but is
  deliberately unset everywhere: re-preparing rewrites `examples.jsonl` and
  invalidates comparability with the runs on disk. Existing runs are anchored by
  `examples_sha256` + per-run `dataset_sha256`. See `datasets/README.md`.
- GPUs 6/7 are frequently occupied by another user. `gpu_sentry.sh` +
  `audit_gpu_isolation.py --sentry <log> --gpus 0,1,2,3,4,5` records
  co-residency; scope it or it reports GPUs you never used.
