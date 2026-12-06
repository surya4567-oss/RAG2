"""Modular observability package for VanillaRAG (Langfuse, OpenTelemetry, psutil, pynvml)."""

from src.observability.config import ObservabilityConfig, get_observability_config
from src.observability.errors import ErrorCategory, ErrorEvent, classify_error, record_error
from src.observability.llm_monitor import LLMCallMetrics, monitored_llm_invoke
from src.observability.resources import (
    collect_local_resources,
    fetch_remote_kaggle_metrics,
    parse_remote_kaggle_headers,
)
from src.observability.tokens import TokenTracker, TokenUsage, get_token_tracker
from src.observability.tracer import (
    get_current_trace_id,
    get_trace_collector,
    start_query_trace,
    trace_stage,
)

__all__ = [
    "ObservabilityConfig",
    "get_observability_config",
    "ErrorCategory",
    "ErrorEvent",
    "classify_error",
    "record_error",
    "LLMCallMetrics",
    "monitored_llm_invoke",
    "collect_local_resources",
    "fetch_remote_kaggle_metrics",
    "parse_remote_kaggle_headers",
    "TokenTracker",
    "TokenUsage",
    "get_token_tracker",
    "get_current_trace_id",
    "get_trace_collector",
    "start_query_trace",
    "trace_stage",
]
