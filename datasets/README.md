# Datasets

## Canonical format

Datasets are JSON Lines. Each line is one example:

```json
{
  "id": "unique-example-id",
  "messages": [{"role": "user", "content": "What is 2 + 2?"}],
  "expected": {"answer": "4"},
  "metadata": {"category": "arithmetic", "source": "fixture", "license": "repository-test-fixture"}
}
```

`messages` is the preferred field. A plain `prompt` string field is also accepted
for completion-mode benchmarks (see `qeval.schemas.Example`).

## fixtures/

`fixtures/smoke.jsonl` is the ten-example infrastructure smoke test (spec section
8.3). It is not a scientific benchmark — it exists to prove the harness itself
works: factual recall, arithmetic, unicode, Japanese/Korean/Chinese text, JSON
generation, stop-token handling, and empty-output handling.

## fixtures/agent_repo_tasks/

Twenty self-validating multi-step repair tasks for the agent ladder — a small
broken Python project per task, scored by running its pytest suite. See that
directory's README for the authoring rules; the two properties every task must
have (fails as committed, passes after a minimal fix) are enforced by
`tests/unit/test_agent_repo_tasks.py`.

## Raw downloaded benchmarks

Real benchmark data (MMLU, GSM8K, etc.) is not vendored into this repository.
Register a dataset in `manifests/datasets.yaml` and download it into a gitignored
location (`datasets/raw/` or `${QEVAL_MODEL_ROOT}`-adjacent storage) — never commit
large or license-encumbered datasets to git.

## Revision pinning — read before re-preparing anything

A benchmark config carries two different pins, and confusing them is easy:

- `revision` / `external_source.revision` pins the **tool** that defines the
  benchmark (lm-evaluation-harness, evalplus, the gorilla repo). It is only
  forwarded to the data loader when the converter reads that repository
  directly as a git checkout.
- `external_source.data_revision` pins the **Hugging Face dataset repo** the
  rows are downloaded from. These are different namespaces: evalplus commit
  `26d6d00b` is not a revision of `evalplus/humanevalplus`, and sending it to
  the Hub 404s.

**`data_revision` is unset for every benchmark prepared so far**, so those were
prepared from whatever the Hub served that day, recorded honestly as
`hf_revision: null` in `prepare_manifest.json`. It is deliberately not being
backfilled: `benchmark prepare` rewrites `examples.jsonl`, which changes its
sha256 and can change row contents and ordering, and every run on disk records
`dataset_sha256` in its `dataset.json`. Re-preparing would therefore invalidate
comparability with the existing runs — the whole published ladder — while
proving nothing about them.

What *does* anchor reproducibility for the existing runs:

- `examples_sha256` in `datasets/prepared/<id>/prepare_manifest.json` — the
  exact content that was prepared.
- `dataset_sha256` in each run's `dataset.json` — the exact content that run
  was scored against.
- `subsets/*.json` — frozen id-lists, committed, so a subset is reproducible
  even if the underlying file is re-prepared.

Set `data_revision` on **new** benchmarks from the start. For the existing ones,
pinning them is a fork-the-dataset decision that has to be taken together with
re-running the board, not an in-place edit.
