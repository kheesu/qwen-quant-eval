"""Re-score a completed run dir with the correct evaluator, from saved
responses (no re-inference). Usage: _rescore.py <run_dir> <evaluator_id>"""
import json, sys, statistics
from pathlib import Path
from qeval.config import load_yaml
from qeval.schemas import BenchmarkSection, GenerationResponse
from qeval.benchmarks.registry import get_benchmark
from qeval.evaluators import get_evaluator

rd = Path(sys.argv[1]); evaluator_id = sys.argv[2]
cfg = load_yaml(rd / "resolved_config.yaml")
bsec = BenchmarkSection.model_validate(cfg["benchmark"])
examples = {e.id: e for e in get_benchmark(bsec.id).load_examples(bsec)}
req2ex = {}
for l in open(rd / "requests.jsonl"):
    r = json.loads(l); req2ex[r["request_id"]] = r["example_id"]
ev = get_evaluator(evaluator_id)
vals = []
for l in open(rd / "responses.jsonl"):
    resp = GenerationResponse.model_validate_json(l)
    ex = examples.get(req2ex.get(resp.request_id))
    if ex is None: continue
    outs = ev.evaluate(ex, resp)
    prim = next((o for o in outs if o.value is not None), None)
    if prim is not None:
        vals.append(prim.value)
metric = outs[0].metric if outs else "?"
acc = round(statistics.mean(vals), 3) if vals else "n/a"
print(f"{bsec.id}: {evaluator_id} -> {metric} = {acc} (n={len(vals)})")
