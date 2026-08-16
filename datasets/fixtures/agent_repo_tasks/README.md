# Agent repo tasks

Twenty small, self-validating Python repair tasks for the multi-turn agent
ladder. Each task seeds a tiny broken project into the agent's sandbox, asks the
agent to make the test suite pass, and is scored by running that suite in the
pinned validator environment (`infra/task_validator`).

Deliberately **not** SWE-bench: its validation is Docker-per-task and Docker is
not usable on this machine, and a cheap instrument is the right thing to build
first anyway. The BFCL probe changed that campaign's design by 85x; the same
logic applies here — measure the harness on something cheap before spending
GPU-hours on it.

## Layout

```
tasks.jsonl        one AgentTask per line
repos/<slug>/      the starting state seeded into the sandbox
  <source>.py      deliberately broken or incomplete
  tests/           the validator's target; restored before scoring
```

`workspace_dir` is copied into the sandbox root before the agent starts, so the
agent sees the project at its working directory. `validator_command` runs in the
same directory afterwards.

## Authoring rules

1. **Stdlib only.** `pytest` is the sole dependency, and it lives in the
   validator environment. Anything else makes the fixture non-portable and
   widens what a task is really testing.
2. **Deterministic and offline.** No clocks, no network, no randomness, no
   dependence on anything outside the working directory. Two runs of the same
   rung must differ only by the model.
3. **Fails as committed, passes after a well-defined minimal fix.** Both halves
   are verified — a fixture that cannot pass scores every rung 0 for reasons
   that have nothing to do with the model.
4. **Fail as an ordinary test failure (pytest exit 1), never at collection
   (exit 2).** Scoring treats exit 2-5 as "the tests did not run", which is a
   broken-fixture signal. Tasks that require creating a new module therefore
   import it *inside* the test body, not at module scope — see
   `split-tokens` and `extract-validators`.
5. **`validator_protected_paths: ["tests"]`** on every task. Without it an agent
   can pass by rewriting the tests it was asked to satisfy, and it would be
   scored as a success.
6. **5-15 tool calls.** Enough steps for multi-turn compounding to show up,
   short enough that a six-rung ladder is affordable.

## Categories

| category | count | shape |
|---|---|---|
| `bug_fix` | 6 | one wrong line in a single file, one or more failing tests |
| `multi_file_trace` | 5 | the bug is in module A; the failing test only imports module B |
| `implement_stub` | 4 | a function raises `NotImplementedError`; the tests are the spec |
| `refactor` | 3 | behaviour-preserving change the tests already assume |
| `config_data_bug` | 2 | a wrong constant in a JSON file, traced through the code |

The mix is deliberate. `bug_fix` is the floor — if a rung cannot do these, it
cannot do anything agentic. `multi_file_trace` is where multi-turn compounding
should first appear, because the agent must read a file the failure does not
name. `implement_stub` isolates generation from navigation.

## Verifying the fixtures

Both properties, for every repo:

```bash
cd infra/task_validator && uv sync --locked          # once
# fails as committed (expect exit 1 everywhere):
cd datasets/fixtures/agent_repo_tasks/repos
for d in */; do (cd "$d" && uv run --project ../../../../../infra/task_validator \
  -- python -m pytest -q --tb=no tests >/dev/null 2>&1; echo "$d=$?"); done
```

The "passes after the intended fix" half is checked by
`tests/unit/test_agent_repo_tasks.py`, which applies a reference solution to a
scratch copy of each repo. That test is what keeps a fixture from silently
becoming unsolvable.
