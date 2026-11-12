# Harbor harness infrastructure

Pinned **uv** environment for [Harbor](https://pypi.org/project/harbor/)
(`harbor==0.24.0`, PyPI, Python 3.12), the runner for Harbor-format benchmark
datasets (SWE-rebench-07-2026, DeepSWE 1.1, Terminal-Bench 2.x). Kept
separate from the core `qeval` project (spec 4.1): nothing here is imported by
`qeval`; the adapter (`qeval.agents.harbor:HarborHarness`) invokes it as a
subprocess:

```
uv run --project infra/harbor harbor run -c <per-task job.yaml> -y
```

## Why a pinned env and not `uvx harbor`

`uvx harbor` resolves whatever is current on PyPI at launch time. Harbor
publishes a nightly (`0.24.1.devYYYYMMDD`, one per day as of 2026-10-18), so
two launches a day apart can run different harness code with no record of
it. The harness version is part of the condition; `pyproject.toml` + `uv.lock`
here make it a recorded one. `uvx harbor ...` is fine for *browsing*
(`harbor datasets list`, `harbor view`), never for a cell.

## Preparing

```bash
cd infra/harbor && uv sync --locked          # installs harbor 0.24.0 (93 packages)
uv run harbor --version                      # -> 0.24.0
```

Status 2026-10-18: synced on sirius; `harbor datasets download` of both target
datasets succeeded; the oracle agent ran one swe-rebench task end to end
(reward 1.0). **No model run has gone through this adapter.**

## How a task runs (what the adapter relies on, verified in 0.24.0 source)

- `harbor run -c job.yaml`: the adapter writes one `JobConfig` per task
  (`harbor.models.job.config.JobConfig`; validated against Harbor's own model
  in `tests/unit/test_harbor_harness.py`).
- Agent `mini-swe-agent` (`harbor/agents/installed/mini_swe_agent.py`):
  Harbor installs mini **inside the task container** with
  `uv tool install mini-swe-agent==<kwargs.version>` (we pin 2.4.5, the same
  release as `infra/mini_swe_agent`), then runs
  `mini-swe-agent --yolo --model=<m> --task=... --output=... --cost-limit 0
  -c mini -c model.model_kwargs.timeout=3600 -c /tmp/mswea-config/custom.yaml
  --exit-immediately`. `custom.yaml` is our `config_file` kwarg, copied in by
  Harbor and layered LAST; mini `recursive_merge`s `-c` layers, so our
  `agent.step_limit`, `agent.wall_time_limit_seconds` and the full
  `model.model_kwargs` sampler block (incl. our litellm timeout) win.
- Model routing: `model_name: openai/<api_model>` → litellm provider `openai`;
  Harbor passes `OPENAI_BASE_URL`/`OPENAI_API_BASE`/`OPENAI_API_KEY` from the
  agent's `env` through to the container. The URL must be reachable from the
  container: the engine listens on `0.0.0.0`, and the adapter hands the
  container `host.docker.internal` (compose overlay `extra_hosts:
  host-gateway`) or `$QEVAL_HARBOR_MODEL_HOST` (e.g. the docker bridge IP).
- Images: a task with `environment.docker_image` (DeepSWE) runs that prebuilt
  image; otherwise Harbor builds `environment/Dockerfile` (swe-rebench:
  `FROM docker.io/swerebenchv2/<task>:v0.1.0` + uv + `/logs`). Builds go
  through BuildKit, so a base image used only by a build does NOT appear in
  `docker images` — pull explicitly (`scripts/prepare_harbor_dataset.py
  pull-images`) so the preflight can check presence.
- Timeouts: agent = `override_timeout_sec` (wall + 300 s), verifier = task's
  `task.toml` value restated; on `AgentTimeoutError` Harbor still runs the
  verifier (`trial/single_step.py`).
- Outputs: `<jobs_dir>/<job>/<task>__<id>/result.json` (rewards, exception,
  timings, token counts), `agent/mini-swe-agent.trajectory.json`,
  `verifier/{reward.txt,test-stdout.txt}`, `trial.log`. The adapter copies the
  whole trial into the run dir (`harness_artifacts_<task>/harbor_trial/`).

## Not yet validated

- A model run (anything after `OPENAI_BASE_URL` is set in the container).
- DeepSWE's `no-network` agent phase with the engine host allowlisted.
- Container-to-host reachability on sirius with the chosen bind address.
