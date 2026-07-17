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

## Raw downloaded benchmarks

Real benchmark data (MMLU, GSM8K, etc.) is not vendored into this repository.
Register a dataset in `manifests/datasets.yaml` and download it into a gitignored
location (`datasets/raw/` or `${QEVAL_MODEL_ROOT}`-adjacent storage) — never commit
large or license-encumbered datasets to git.
