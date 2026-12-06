"""Error categorization and structured error recording for VanillaRAG."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

logger = logging.getLogger("vanillarag.observability.errors")

_SECRET_PATTERN = re.compile(
    r"(gsk_[A-Za-z0-9_\-]+|pk-lf-[A-Za-z0-9_\-]+|sk-lf-[A-Za-z0-9_\-]+|Bearer\s+[A-Za-z0-9._\-]+)",
    re.IGNORECASE,
)


class ErrorCategory(str, Enum):
    QUERY_PROCESSING = "query_processing_error"
    RETRIEVAL = "retrieval_error"
    METADATA_FILTERING = "metadata_filtering_error"
    RERANKING = "reranking_error"
    CONTEXT_CONSTRUCTION = "context_construction_error"
    LLM_INFERENCE = "llm_inference_error"
    HTTP_429 = "http_429_rate_limit"
    HTTP_500 = "http_500_server_error"
    HTTP_503 = "http_503_service_unavailable"
    CONNECTION_ERROR = "connection_error"
    TIMEOUT = "timeout_error"
    GPU_OOM = "gpu_memory_error"
    SERVER_DISCONNECTED = "model_server_disconnected"
    UNEXPECTED = "unexpected_exception"


@dataclass(frozen=True)
class ErrorEvent:
    trace_id: str
    stage: str
    category: str
    message: str
    timestamp: str
    exception_type: str
    status: str = "error"
    http_status: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sanitize_message(text: str) -> str:
    """Redact API keys/tokens from error messages before logging."""
    return _SECRET_PATTERN.sub("[REDACTED]", text or "")


def extract_http_status(exc: BaseException) -> Optional[int]:
    """Extract HTTP status code from httpx/requests/urllib/OpenAI-style exceptions."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    resp = getattr(exc, "response", None)
    if resp is not None and isinstance(getattr(resp, "status_code", None), int):
        return int(resp.status_code)
    match = re.search(r"\b(429|500|502|503|504)\b", str(exc))
    if match:
        return int(match.group(1))
    return None


def classify_error(exc: BaseException, stage: str = "") -> ErrorCategory:
    """Categorize an exception using HTTP status, message signals, and pipeline stage."""
    msg = str(exc).lower()
    http_status = extract_http_status(exc)

    if http_status == 429 or "rate limit" in msg or "too many requests" in msg:
        return ErrorCategory.HTTP_429
    if http_status == 503 or "service unavailable" in msg:
        return ErrorCategory.HTTP_503
    if http_status == 500 or "internal server error" in msg:
        return ErrorCategory.HTTP_500

    if "out of memory" in msg or "cuda error" in msg or "cublas" in msg or "vram" in msg:
        return ErrorCategory.GPU_OOM
    if isinstance(exc, TimeoutError) or "timed out" in msg or "timeout" in msg:
        return ErrorCategory.TIMEOUT
    if "remote end closed" in msg or "disconnected" in msg or "ngrok" in msg or "502" in msg:
        return ErrorCategory.SERVER_DISCONNECTED
    if isinstance(exc, ConnectionError) or "connection" in msg or "connecterror" in type(exc).__name__.lower():
        return ErrorCategory.CONNECTION_ERROR

    stage_norm = (stage or "").lower()
    if "query" in stage_norm or "router" in stage_norm:
        return ErrorCategory.QUERY_PROCESSING
    if "filter" in stage_norm:
        return ErrorCategory.METADATA_FILTERING
    if "rerank" in stage_norm:
        return ErrorCategory.RERANKING
    if "context" in stage_norm:
        return ErrorCategory.CONTEXT_CONSTRUCTION
    if "llm" in stage_norm or "generation" in stage_norm:
        return ErrorCategory.LLM_INFERENCE
    if any(k in stage_norm for k in ("dense", "sparse", "retrieval", "rrf", "fusion")):
        return ErrorCategory.RETRIEVAL

    return ErrorCategory.UNEXPECTED


def record_error(
    exc: BaseException,
    *,
    trace_id: str,
    stage: str,
    collector: Any = None,
) -> ErrorEvent:
    """Record a structured ErrorEvent without suppressing the original exception."""
    category = classify_error(exc, stage=stage)
    event = ErrorEvent(
        trace_id=trace_id or "no-trace",
        stage=stage,
        category=category.value,
        message=sanitize_message(str(exc))[:500],
        timestamp=datetime.now(timezone.utc).isoformat(),
        exception_type=type(exc).__name__,
        status="error",
        http_status=extract_http_status(exc),
    )
    logger.error(json.dumps(event.to_dict(), ensure_ascii=False))
    if collector is not None:
        collector.add_error(event)
    return event
