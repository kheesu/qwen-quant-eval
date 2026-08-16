# Agent-task validator environment

Pinned **uv** environment that runs the `validator_command` of an agent task
(`qeval.agents.validation.run_task_validator`). Kept separate from the core
`qeval` project *and* from `infra/mini_swe_agent`, for two different reasons:

- **Not the core project.** `pytest` is a dev-group dependency of `qeval`; a
  scored run must not depend on dev tooling being installed, and the core
  package never grows dependencies for scoring subprocesses (spec 4.1).
- **Not the agent's environment.** The agent runs `--yolo`, i.e. it executes
  shell commands of its own choosing inside the sandbox. If scoring imported
  from the same environment the agent can modify, an agent could change what
  its own validator sees. Two environments means tampering with the iteration
  environment cannot change the verdict.

Note that `infra/mini_swe_agent` *also* carries pytest — deliberately. That one
is so the agent can run `python -m pytest` to see the failure it is asked to
fix. This one is what decides whether it succeeded.

## Preparing

```bash
cd infra/task_validator && uv sync --locked
```

Network-gated and explicit (spec 2), like every other `infra/` environment.
`run_task_validator` fails closed with `ExternalToolUnavailable` if `.venv` is
missing, rather than silently scoring tasks as failed.

## Status

`pytest>=8.2,<9` is pinned in `pyproject.toml` with a committed `uv.lock`.
`uv sync` has not been run here; the first scored agent run must do it.
