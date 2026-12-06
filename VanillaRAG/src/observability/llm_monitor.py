"""Remote/Kaggle LLM monitoring, latency breakdown, and Langfuse generation tracking."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from src.observability.config import get_observability_config
from src.observability.errors import classify_error, extract_http_status, record_error
from src.observability.resources import fetch_remote_kaggle_metrics, parse_remote_kaggle_headers
from src.observability.tokens import get_token_tracker
from src.observability.tracer import get_langfuse_client, get_trace_collector


@dataclass
class LLMCallMetrics:
    role: str
    model_name: str
    model_version: str = ""
    provider: str = ""
    client_latency_ms: float = 0.0
    server_generation_latency_ms: Optional[float] = None
    ttft_ms: Optional[float] = None
    tokens_per_second: Optional[float] = None
    status: str = "ok"
    http_status_code: Optional[int] = None
    timeout_seconds: Optional[float] = None
    timed_out: bool = False
    finish_reason: Optional[str] = None
    server_available: bool = True
    error_category: Optional[str] = None
    remote_resources: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _extract_messages_text(messages: List[Any]) -> str:
    parts = []
    for m in messages:
        content = getattr(m, "content", None)
        if content is None and isinstance(m, dict):
            content = m.get("content", "")
        if content:
            parts.append(str(content))
    return "\n".join(parts)


def monitored_llm_invoke(
    invoke_fn: Callable[[], Any],
    *,
    role: str,
    model_name: str,
    provider: str,
    messages: List[Any],
    context_text: str = "",
    timeout_seconds: Optional[float] = None,
    llm_obj: Any = None,
) -> Any:
    """Execute an LLM call while capturing latency, tokens, HTTP status, and remote Kaggle metrics."""
    collector = get_trace_collector()
    cfg = collector.config if collector is not None else get_observability_config()
    trace_id = collector.trace_id if collector is not None else "no-trace"

    # Propagate common trace ID header to Kaggle/OpenAI-compatible client if supported
    if llm_obj is not None and hasattr(llm_obj, "default_headers"):
        headers = dict(getattr(llm_obj, "default_headers") or {})
        headers[cfg.kaggle_trace_header] = trace_id
        try:
            llm_obj.default_headers = headers
        except Exception:
            pass

    prompt_text = _extract_messages_text(messages)
    start_perf = time.perf_counter()
    lf = get_langfuse_client(cfg) if cfg.enabled else None
    metrics = LLMCallMetrics(
        role=role,
        model_name=model_name,
        provider=provider,
        timeout_seconds=timeout_seconds,
    )

    try:
        response = invoke_fn()
        elapsed_s = time.perf_counter() - start_perf
        metrics.client_latency_ms = round(elapsed_s * 1000.0, 2)

        resp_meta = getattr(response, "response_metadata", None) or {}
        if isinstance(resp_meta, dict):
            metrics.model_version = str(resp_meta.get("model_name") or resp_meta.get("model") or model_name)
            metrics.finish_reason = resp_meta.get("finish_reason") or resp_meta.get("stop_reason")
            resp_headers = resp_meta.get("headers") or resp_meta.get("http_headers")
            remote = parse_remote_kaggle_headers(resp_headers, cfg.kaggle_metrics_header)
            if remote is None and cfg.kaggle_metrics_url and provider in ("kaggle", "colab", "remote", "openai"):
                remote = fetch_remote_kaggle_metrics(cfg.kaggle_metrics_url)
            if remote:
                metrics.remote_resources = remote
                metrics.server_generation_latency_ms = remote.get("generation_latency_ms")
                if remote.get("ttft_ms") is not None:
                    metrics.ttft_ms = remote.get("ttft_ms")
                if collector is not None:
                    collector.remote_resources = remote

        completion_text = getattr(response, "content", "") or ""
        token_usage = get_token_tracker().extract_or_estimate(
            response=response,
            prompt_text=prompt_text,
            context_text=context_text,
            completion_text=str(completion_text),
            model_name=model_name,
            duration_seconds=elapsed_s,
        )
        metrics.tokens_per_second = token_usage.tokens_per_second
        metrics.http_status_code = 200

        if lf is not None:
            try:
                with lf.start_as_current_observation(
                    trace_context={"trace_id": trace_id},
                    name=f"llm.{role}",
                    as_type="generation",
                    model=model_name,
                    input=prompt_text if cfg.capture_content else {"prompt_tokens": token_usage.prompt_tokens},
                    output=str(completion_text) if cfg.capture_content else {"completion_tokens": token_usage.completion_tokens},
                    usage_details={
                        "input": token_usage.prompt_tokens,
                        "output": token_usage.completion_tokens,
                        "total": token_usage.total_tokens,
                    },
                    metadata={
                        **metrics.to_dict(),
                        "token_source": token_usage.source,
                        "context_tokens": token_usage.context_tokens,
                    },
                ):
                    pass
            except Exception:
                pass

        if collector is not None:
            collector.add_llm_call(metrics.to_dict(), token_usage=token_usage)
        return response

    except Exception as exc:
        elapsed_s = time.perf_counter() - start_perf
        metrics.client_latency_ms = round(elapsed_s * 1000.0, 2)
        metrics.status = "error"
        metrics.http_status_code = extract_http_status(exc)
        cat = classify_error(exc, stage=f"llm_{role}")
        metrics.error_category = cat.value
        metrics.timed_out = cat.value == "timeout_error"
        metrics.server_available = cat.value not in ("connection_error", "model_server_disconnected", "http_503_service_unavailable")

        if collector is not None:
            collector.add_llm_call(metrics.to_dict(), token_usage=None)
            record_error(exc, trace_id=trace_id, stage=f"llm_{role}", collector=collector)

        if lf is not None:
            try:
                with lf.start_as_current_observation(
                    trace_context={"trace_id": trace_id},
                    name=f"llm.{role}",
                    as_type="generation",
                    model=model_name,
                    level="ERROR",
                    status_message=f"{cat.value}: {type(exc).__name__}",
                    metadata=metrics.to_dict(),
                ):
                    pass
            except Exception:
                pass
        raise
