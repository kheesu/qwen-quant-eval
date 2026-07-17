from qeval.engines.mock import MockEngineAdapter
from qeval.performance.concurrency import run_concurrency_sweep
from qeval.performance.energy import compute_energy_report
from qeval.performance.kv_cache import confirm_kv_cache
from qeval.performance.latency import run_latency_benchmark
from qeval.performance.mtp import extract_mtp_stats
from qeval.performance.workload import WorkloadSpec, build_prompt


def test_build_prompt_respects_word_count() -> None:
    prompt = build_prompt(50)
    assert len(prompt.split()) == 50


def test_latency_benchmark_against_mock_engine() -> None:
    engine = MockEngineAdapter()
    spec = WorkloadSpec(
        prompt_length_words=20, output_length_tokens=16, warmup_count=2, measurement_count=5
    )
    report = run_latency_benchmark(engine, spec)
    assert report.measurement_count == 5
    assert report.failed_count == 0
    assert report.latency_seconds_p50 is not None


def test_concurrency_sweep_against_mock_engine() -> None:
    engine = MockEngineAdapter()
    spec = WorkloadSpec(prompt_length_words=10, output_length_tokens=8)
    report = run_concurrency_sweep(engine, spec, [1, 2, 4])
    assert [level.concurrency for level in report.levels] == [1, 2, 4]
    for level in report.levels:
        assert level.requests_submitted == level.concurrency
        assert level.requests_failed == 0


def test_confirm_kv_cache_matches() -> None:
    assert confirm_kv_cache("f16_f16", {"kv_cache_format": "f16_f16"}) == []


def test_confirm_kv_cache_mismatch() -> None:
    violations = confirm_kv_cache("f16_f16", {"kv_cache_format": "q4_q4"})
    assert violations


def test_extract_mtp_stats_available() -> None:
    stats = extract_mtp_stats(
        2, {"mtp_stats": {"draft_acceptance_rate": 0.7, "mean_accepted_draft_length": 1.4}}
    )
    assert stats.available
    assert stats.draft_acceptance_rate == 0.7


def test_extract_mtp_stats_unavailable_not_inferred() -> None:
    stats = extract_mtp_stats(2, {})
    assert not stats.available
    assert stats.draft_acceptance_rate is None


def test_energy_report_computes_tokens_per_joule() -> None:
    report = compute_energy_report([100.0, 120.0, 110.0], total_tokens=1000, duration_seconds=10.0)
    assert report.available
    assert report.mean_power_watts == 110.0
    assert report.peak_power_watts == 120.0
    assert report.tokens_per_joule is not None


def test_energy_report_unavailable_without_samples() -> None:
    report = compute_energy_report([], total_tokens=1000, duration_seconds=10.0)
    assert not report.available
