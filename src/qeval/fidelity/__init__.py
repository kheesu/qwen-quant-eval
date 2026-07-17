"""Fidelity metrics (project map 7.1): teacher-forced logprob scoring,
top-k-truncated KL divergence, and perplexity, plus the logprob providers that
obtain per-token logprobs from vLLM / llama.cpp.

Nothing here has been validated against a real engine on real hardware — every
artifact records ``validated_on_hardware: false`` and the CLI prints a warning
before running (AGENTS.md: honesty about validation status).
"""
