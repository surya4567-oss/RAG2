"""Token consumption tracking (actual server usage with tokenizer fallback)."""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

try:
    from transformers import AutoTokenizer
except ImportError:  # pragma: no cover
    AutoTokenizer = None  # type: ignore[assignment]


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    context_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    tokens_per_second: Optional[float] = None
    source: str = "estimated"  # "actual" | "estimated" | "mixed"
    model_name: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TokenTracker:
    """Tracks per-query and cumulative token usage, distinguishing actual vs estimated counts."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tokenizers: Dict[str, Any] = {}
        self._total_queries: int = 0
        self._cumulative_prompt_tokens: int = 0
        self._cumulative_completion_tokens: int = 0
        self._cumulative_total_tokens: int = 0
        self._history: List[Dict[str, Any]] = []

    def _get_tokenizer(self, model_name: str) -> Any:
        if not model_name or AutoTokenizer is None:
            return None
        with self._lock:
            if model_name in self._tokenizers:
                return self._tokenizers[model_name]
        try:
            tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        except Exception:
            tok = None
        with self._lock:
            self._tokenizers[model_name] = tok
        return tok

    def count_tokens(self, text: str, model_name: str = "") -> int:
        """Count tokens using the model's local tokenizer, or deterministic word/char fallback."""
        if not text:
            return 0
        tok = self._get_tokenizer(model_name)
        if tok is not None:
            try:
                return len(tok.encode(text, add_special_tokens=False))
            except Exception:
                pass
        # Deterministic approximation (~4 chars per token) when tokenizer isn't cached locally
        return max(1, (len(text) + 3) // 4)

    def extract_or_estimate(
        self,
        *,
        response: Any,
        prompt_text: str,
        context_text: str = "",
        completion_text: str = "",
        model_name: str = "",
        duration_seconds: float = 0.0,
    ) -> TokenUsage:
        """Extract actual usage metadata from an LLM response or fall back to tokenizer estimation."""
        actual_prompt: Optional[int] = None
        actual_completion: Optional[int] = None
        actual_total: Optional[int] = None

        usage_meta = getattr(response, "usage_metadata", None)
        if isinstance(usage_meta, dict):
            actual_prompt = usage_meta.get("input_tokens")
            actual_completion = usage_meta.get("output_tokens")
            actual_total = usage_meta.get("total_tokens")

        resp_meta = getattr(response, "response_metadata", None)
        if isinstance(resp_meta, dict):
            tu = resp_meta.get("token_usage") or resp_meta.get("usage")
            if isinstance(tu, dict):
                if actual_prompt is None:
                    actual_prompt = tu.get("prompt_tokens") or tu.get("input_tokens")
                if actual_completion is None:
                    actual_completion = tu.get("completion_tokens") or tu.get("output_tokens")
                if actual_total is None:
                    actual_total = tu.get("total_tokens")

        context_tokens = self.count_tokens(context_text, model_name) if context_text else 0

        if actual_prompt is not None and actual_completion is not None:
            prompt_tokens = int(actual_prompt)
            completion_tokens = int(actual_completion)
            total_tokens = int(actual_total) if actual_total is not None else (prompt_tokens + completion_tokens)
            source = "actual"
        elif actual_prompt is not None or actual_completion is not None:
            prompt_tokens = int(actual_prompt) if actual_prompt is not None else self.count_tokens(prompt_text, model_name)
            completion_tokens = (
                int(actual_completion) if actual_completion is not None else self.count_tokens(completion_text, model_name)
            )
            total_tokens = int(actual_total) if actual_total is not None else (prompt_tokens + completion_tokens)
            source = "mixed"
        else:
            prompt_tokens = self.count_tokens(prompt_text, model_name)
            completion_tokens = self.count_tokens(completion_text, model_name)
            total_tokens = prompt_tokens + completion_tokens
            source = "estimated"

        tps: Optional[float] = None
        if duration_seconds > 0 and completion_tokens > 0:
            tps = round(completion_tokens / duration_seconds, 2)

        return TokenUsage(
            prompt_tokens=prompt_tokens,
            context_tokens=context_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            tokens_per_second=tps,
            source=source,
            model_name=model_name,
        )

    def record_query_usage(self, trace_id: str, usages: List[TokenUsage]) -> Dict[str, Any]:
        """Aggregate per-query token usage and update cumulative averages."""
        prompt_sum = sum(u.prompt_tokens for u in usages)
        context_sum = sum(u.context_tokens for u in usages)
        completion_sum = sum(u.completion_tokens for u in usages)
        total_sum = sum(u.total_tokens for u in usages)
        sources = sorted({u.source for u in usages}) or ["none"]

        with self._lock:
            self._total_queries += 1
            self._cumulative_prompt_tokens += prompt_sum
            self._cumulative_completion_tokens += completion_sum
            self._cumulative_total_tokens += total_sum
            avg_total = round(self._cumulative_total_tokens / self._total_queries, 2)
            entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "trace_id": trace_id,
                "prompt_tokens": prompt_sum,
                "context_tokens": context_sum,
                "completion_tokens": completion_sum,
                "total_tokens": total_sum,
                "source": sources[0] if len(sources) == 1 else "mixed",
            }
            self._history.append(entry)
            if len(self._history) > 500:
                self._history = self._history[-500:]

            return {
                "query_usage": entry,
                "calls": [u.to_dict() for u in usages],
                "cumulative": {
                    "total_queries": self._total_queries,
                    "total_tokens": self._cumulative_total_tokens,
                    "average_tokens_per_query": avg_total,
                },
            }


_GLOBAL_TOKEN_TRACKER = TokenTracker()


def get_token_tracker() -> TokenTracker:
    return _GLOBAL_TOKEN_TRACKER
