# mini-SWE-agent harness infrastructure

Pinned **uv** environment for the mini-SWE-agent coding-agent harness
(project map 8.2), kept separate from the core `qeval` project (spec 4.1): the
core package never depends on an external agent framework. `qeval` invokes it as
a subprocess (`uv run --project infra/mini_swe_agent mini ...`), mapping its
trajectory into the canonical `AgentTrajectory`.

## Preparing

Two explicit, network-gated steps (nothing implicit — spec 2):

```bash
# 1. Vendor the pinned upstream source (records the commit provenance).
uv run qeval agent prepare --harness configs/harnesses/mini_swe_agent.yaml

# 2. Sync this pinned environment.
cd infra/mini_swe_agent && uv sync --locked
```

`env.lock.yaml`-style status: `mini-swe-agent==2.4.5` is pinned in
`pyproject.toml` with a committed `uv.lock` (metadata-only resolution, 77
packages). `uv sync` (the actual install) has NOT been run here, and the live
launch has NOT been validated against the real tool — the harness config keeps
`validated: false` and `MiniSWEAgentHarness.run()` records that limitation.

## Validating (not yet done)

The harness is validated only when, on a real machine with a served model:

1. `uv sync --locked` in this directory succeeds.
2. `qeval agent validate --harness configs/harnesses/mini_swe_agent.yaml`
   reports `ok: true`.
3. `qeval agent run --harness configs/harnesses/mini_swe_agent.yaml
   --benchmark <tasks.jsonl> --experiment <exp>` completes a task and writes a
   trajectory, with the launch flags confirmed against the pinned commit.

Only then flip `validated: true` in the harness config and drop the
observability limitation in `MiniSWEAgentHarness.run()`.

## Known limitations

- The exact non-interactive CLI flags in `MiniSWEAgentHarness.launch_command`
  (`mini --yolo --output ... --task ...`) follow the documented usage but must
  be re-confirmed against commit `388da74` on the first real run.
- Token and tool-call counts in the mapped result are best-effort until the
  native trajectory schema is confirmed on a real run.
