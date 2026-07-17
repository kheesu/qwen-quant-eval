"""Provider tests against the mock server's per-path routes (no real engine)."""

from __future__ import annotations

from qeval.divergence.teacher_forced import compare_traces
from qeval.engines.openai_http import OpenAIHTTPTransport
from qeval.fidelity.providers import LlamaCppLogitProvider, VLLMLogitProvider
from tests.integration.mock_openai_server import MockOpenAIServer


def test_vllm_provider_parses_prompt_logprobs(mock_server: MockOpenAIServer) -> None:
    mock_server.script.post_routes["/tokenize"] = {"tokens": [10, 20, 30]}
    mock_server.script.post_routes["/completions"] = {
        "choices": [
            {
                "prompt_logprobs": [
                    None,
                    {"20": {"logprob": -0.1, "rank": 1}, "99": {"logprob": -2.0, "rank": 2}},
                    {"30": {"logprob": -0.5, "rank": 1}, "88": {"logprob": -1.0, "rank": 2}},
                ]
            }
        ]
    }
    transport = OpenAIHTTPTransport(base_url=mock_server.base_url, timeout_seconds=5)
    provider = VLLMLogitProvider(transport, api_model="m", top_k=2)
    tokens = provider.tokenize("irrelevant")
    trace = provider.score_tokens(tokens, [1, 2])
    assert trace.token_ids == [20, 30]
    assert trace.reference_token_logprob == [-0.1, -0.5]
    assert trace.bf16_selected_token_rank == [0, 0]  # rank 1 (1-based) -> 0-based
    assert trace.top1_token_id == [20, 30]
    transport.close()


def test_llama_provider_marks_out_of_topk_none(mock_server: MockOpenAIServer) -> None:
    # Every /completion returns the same top-k (ids 20, 99). Scoring tokens
    # [10, 20, 30] at positions [1, 2]: position 1 token=20 is present;
    # position 2 token=30 is NOT in the top-k -> None.
    mock_server.script.post_routes["/tokenize"] = {"tokens": [10, 20, 30]}
    mock_server.script.post_routes["/completion"] = {
        "completion_probabilities": [
            {"top_logprobs": [{"id": 20, "logprob": -0.1}, {"id": 99, "logprob": -2.0}]}
        ]
    }
    transport = OpenAIHTTPTransport(base_url=mock_server.base_url, timeout_seconds=5)
    provider = LlamaCppLogitProvider(transport, top_k=2)
    tokens = provider.tokenize("irrelevant")
    trace = provider.score_tokens(tokens, [1, 2])
    assert trace.reference_token_logprob == [-0.1, None]
    assert trace.bf16_selected_token_rank == [0, None]
    transport.close()


def test_compare_traces_hand_values(mock_server: MockOpenAIServer) -> None:
    mock_server.script.post_routes["/tokenize"] = {"tokens": [10, 20, 30]}
    ref_body = {
        "choices": [
            {
                "prompt_logprobs": [
                    None,
                    {"20": {"logprob": -0.1, "rank": 1}, "99": {"logprob": -2.0, "rank": 2}},
                    {"30": {"logprob": -0.5, "rank": 1}, "88": {"logprob": -1.0, "rank": 2}},
                ]
            }
        ]
    }
    mock_server.script.post_routes["/completions"] = ref_body
    transport = OpenAIHTTPTransport(base_url=mock_server.base_url, timeout_seconds=5)
    provider = VLLMLogitProvider(transport, api_model="m", top_k=2)
    tokens = provider.tokenize("x")
    ref = provider.score_tokens(tokens, [1, 2])
    comparison = compare_traces(ref, ref)  # identical -> perfect agreement
    assert comparison.top1_agreement == [True, True]
    assert comparison.topk_overlap == [1.0, 1.0]
    assert all(kl is not None and abs(kl) < 1e-9 for kl in comparison.topk_truncated_kl)
    transport.close()
