"""concurrent_map is what turns a server's --parallel slots into throughput:
it must preserve order and actually run requests in parallel."""
import time

from qeval.engines.openai_http import concurrent_map


def test_preserves_order() -> None:
    # reverse-delay so a naive unordered gather would scramble results
    def fn(x):
        time.sleep((5 - x) * 0.01)
        return x * 10
    assert concurrent_map(fn, [0, 1, 2, 3, 4], concurrency=4) == [0, 10, 20, 30, 40]


def test_runs_in_parallel() -> None:
    def fn(_):
        time.sleep(0.2)
        return 1
    reqs = [None] * 8
    t = time.monotonic()
    out = concurrent_map(fn, reqs, concurrency=8)
    elapsed = time.monotonic() - t
    assert out == [1] * 8
    assert elapsed < 0.8, f"expected ~0.2s parallel, got {elapsed:.2f}s (ran sequentially?)"


def test_sequential_fallback_at_concurrency_one() -> None:
    calls = []
    concurrent_map(lambda x: calls.append(x) or x, [1, 2, 3], concurrency=1)
    assert calls == [1, 2, 3]
