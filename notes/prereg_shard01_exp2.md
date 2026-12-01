# Pre-Registration: Held-Out Experiment 2 Replication (`shard_01`)

**Date:** 2026-12-01 (committed prior to pulling `shard_01` evaluation images or running any intervention trajectory on `shard_01`)
**Motivation:** `shard_00` (50 instances) was used for Commitment Gap discovery, five Exp 1 pilot wording iterations, and Exp 2 evaluation, and Exp 2 compared a T640 nudge arm against a `sirius` control. This pre-registered replication evaluates the frozen `commit-nudge-v1` condition against a **same-host** un-nudged `IQ2_M` control on the 50 completely disjoint SWE-bench Verified instances in `datasets/prepared/swe-bench-verified/subsets/shard_01.json`.

## Frozen Condition Specification

- **Model & Engine:** `qwen36-27b-gguf-iq2-m` (`sha256: df70ee8d...`), `llama.cpp` (`b10060-635cdd5fc`), `--ctx-size 131072 --parallel 1 --n-gpu-layers 99`, single RTX 3090 per run on `aicoss-PowerEdge-T640`.
- **Host Limits (identical across both arms):** `QEVAL_AGENT_CONTAINER_LIMITS="--memory=32g --memory-swap=32g --pids-limit=4096 --cpu-shares=50"`, `nice -n 10`, `MemAvailable >= 20 GiB`.
- **Control Arm:** `configs/harnesses/mini_swe_agent_swebench.yaml` (`calls75-wall3600s-tools300`, no prompt suffix).
- **Treatment Arm:** `configs/harnesses/mini_swe_agent_swebench_nudge.yaml` (`calls75-wall3600s-tools300-promptcommit-nudge-v1`, frozen 47-token suffix verbatim from `reports/exp1_state_swap/nudge_commit.txt`).
- **Seeds:** Paired seeds `{42, 43, 44}` (or `{42, 43}` if time-bounded at 24h; both arms run identical seed sets on identical hardware).

## Pre-Registered Endpoints & Statistical Tests

All confidence intervals and p-values use **50-instance cluster bootstrap** (resampling instances with all their seeds, 4,000 draws, explicit two-sided tail count).

1. **Primary Endpoint — Delay Clock RMST ($\tau = 50$ steps):**
   - `first_gold_edit_step - first_gold_view_step`, right-censored at `n_steps - first_gold_view_step` for runs that view but never edit a gold file.
   - **Directional prediction:** Treatment RMST < Control RMST (`delta < 0`), replicating `shard_00`'s `−3.96 steps`.
2. **Secondary Endpoint — Paired Resolve Rate:**
   - Instance-mean resolve difference (cluster bootstrap CI & p-value; Wilcoxon signed-rank on per-instance mean deltas; exact sign test on split instances).
   - **Directional prediction:** Treatment resolve > Control resolve (`delta > 0`).
3. **Discriminant (Mechanism-Specificity) Predictions:**
   - `first_edit_step` and `n_steps` decrease (`delta < 0`).
   - `first_gold_view_step`, `n_edits`, and `patch_nongold_files` remain approximately flat (no premature blind editing or off-target file edits).
   - `n_reverts` and termination-stage breakdown (`step_cut` vs `wall_cut` vs `wrong_patch`) reported symmetrically.
