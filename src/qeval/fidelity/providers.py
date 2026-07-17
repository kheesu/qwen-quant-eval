"""LogitProviders over the vLLM / llama.cpp HTTP APIs.

Both obtain only top-k logprobs (an HTTP serving limitation), so traces carry
None where the scored token fell outside the returned top-k, and KL is the
top-k-truncated approximation. NEITHER has been validated against a running
engine — the parsing follows the documented response shapes and fails closed
(raises) on an unrecognized shape rather than guessing.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from qeval.divergence.teacher_forced import LogitTrace
from qeval.engines.openai_http import OpenAIHTTPTransport
from qeval.errors import QEvalError


class LogitProviderError(QEvalError):
    """The engine response could not be parsed into a LogitTrace."""


def _raise_if_error(error: object, context: str) -> None:
    if error is not None:
        raise LogitProviderError(f"{context}: {error}")


class VLLMLogitProvider:
    """Scores prompt tokens in one /completions call using vLLM's
    ``prompt_logprobs`` extension (echo + prompt_logprobs=k). vLLM reports the
    actual prompt token's logprob and exact rank even outside the top-k."""

    def __init__(self, transport: OpenAIHTTPTransport, api_model: str, top_k: int = 8) -> None:
        self._t = transport
        self.api_model = api_model
        self.top_k = top_k

    def tokenize(self, text: str) -> list[int]:
        body, error = self._t.post_json("/tokenize", {"model": self.api_model, "prompt": text})
        _raise_if_error(error, "vLLM /tokenize failed")
        tokens = body.get("tokens")
        if not isinstance(tokens, list):
            raise LogitProviderError(f"vLLM /tokenize returned no 'tokens' list: {body}")
        return [int(t) for t in tokens]

    def score_tokens(self, token_ids: Sequence[int], positions: Sequence[int]) -> LogitTrace:
        body, error = self._t.completion(
            model=self.api_model,
            prompt=list(token_ids),
            max_tokens=1,
            temperature=0.0,
            echo=True,
            extra={"prompt_logprobs": self.top_k},
        )
        _raise_if_error(error, "vLLM /completions failed")
        try:
            prompt_logprobs = body["choices"][0]["prompt_logprobs"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LogitProviderError(f"vLLM response missing prompt_logprobs: {exc}") from exc

        ref_lp: list[float | None] = []
        ref_rank: list[int | None] = []
        top1: list[int] = []
        topk_ids: list[list[int]] = []
        topk_lp: list[list[float]] = []
        for p in positions:
            entry = prompt_logprobs[p] if 0 <= p < len(prompt_logprobs) else None
            if not isinstance(entry, dict):
                ref_lp.append(None)
                ref_rank.append(None)
                top1.append(-1)
                topk_ids.append([])
                topk_lp.append([])
                continue
            # entry: {str(token_id): {"logprob": f, "rank": int}}
            items = sorted(entry.items(), key=lambda kv: kv[1]["logprob"], reverse=True)
            ids = [int(k) for k, _ in items]
            lps = [float(v["logprob"]) for _, v in items]
            topk_ids.append(ids)
            topk_lp.append(lps)
            top1.append(ids[0] if ids else -1)
            scored = str(token_ids[p])
            if scored in entry:
                ref_lp.append(float(entry[scored]["logprob"]))
                rank = entry[scored].get("rank")
                ref_rank.append(int(rank) - 1 if rank is not None else None)
            else:
                ref_lp.append(None)
                ref_rank.append(None)

        return LogitTrace(
            positions=list(positions),
            token_ids=[int(token_ids[p]) for p in positions],
            top_k=self.top_k,
            reference_token_logprob=ref_lp,
            bf16_selected_token_rank=ref_rank,
            top1_token_id=top1,
            topk_token_ids=topk_ids,
            topk_logprobs=topk_lp,
        )


class LlamaCppLogitProvider:
    """Scores each requested position with an incremental single-token
    /completion call (n_probs=k, cache_prompt). Uses the engine's NATIVE
    endpoints, so construct its transport with base_url = endpoint (no /v1)."""

    def __init__(self, native_transport: OpenAIHTTPTransport, top_k: int = 8) -> None:
        self._t = native_transport
        self.top_k = top_k

    def tokenize(self, text: str) -> list[int]:
        body, error = self._t.post_json("/tokenize", {"content": text})
        _raise_if_error(error, "llama.cpp /tokenize failed")
        tokens = body.get("tokens")
        if not isinstance(tokens, list):
            raise LogitProviderError(f"llama.cpp /tokenize returned no 'tokens': {body}")
        return [int(t) for t in tokens]

    def _parse_probs(self, entry: dict[str, Any]) -> list[tuple[int, float]]:
        # Modern llama.cpp: {"top_logprobs": [{"id": int, "logprob": float, ...}]}
        top = entry.get("top_logprobs")
        if isinstance(top, list) and top and "id" in top[0] and "logprob" in top[0]:
            return [(int(e["id"]), float(e["logprob"])) for e in top]
        raise LogitProviderError(
            "unrecognized llama.cpp completion_probabilities shape (need "
            "top_logprobs with id+logprob); refusing to guess"
        )

    def score_tokens(self, token_ids: Sequence[int], positions: Sequence[int]) -> LogitTrace:
        ref_lp: list[float | None] = []
        ref_rank: list[int | None] = []
        top1: list[int] = []
        topk_ids: list[list[int]] = []
        topk_lp: list[list[float]] = []
        for p in positions:
            prefix = list(token_ids[:p])
            body, error = self._t.post_json(
                "/completion",
                {
                    "prompt": prefix,
                    "n_predict": 1,
                    "n_probs": self.top_k,
                    "temperature": 0.0,
                    "cache_prompt": True,
                },
            )
            _raise_if_error(error, f"llama.cpp /completion failed at position {p}")
            probs = body.get("completion_probabilities")
            if not probs:
                raise LogitProviderError("llama.cpp response missing completion_probabilities")
            pairs = self._parse_probs(probs[0])
            pairs.sort(key=lambda idlp: idlp[1], reverse=True)
            ids = [i for i, _ in pairs]
            lps = [lp for _, lp in pairs]
            topk_ids.append(ids)
            topk_lp.append(lps)
            top1.append(ids[0] if ids else -1)
            scored = int(token_ids[p])
            if scored in ids:
                j = ids.index(scored)
                ref_lp.append(lps[j])
                ref_rank.append(j)
            else:
                ref_lp.append(None)
                ref_rank.append(None)

        return LogitTrace(
            positions=list(positions),
            token_ids=[int(token_ids[p]) for p in positions],
            top_k=self.top_k,
            reference_token_logprob=ref_lp,
            bf16_selected_token_rank=ref_rank,
            top1_token_id=top1,
            topk_token_ids=topk_ids,
            topk_logprobs=topk_lp,
        )
