"""OpenTelemetry and Langfuse distributed tracing for VanillaRAG."""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
from opentelemetry.trace import Status, StatusCode

try:
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
except ImportError:  # pragma: no cover
    OTLPSpanExporter = None  # type: ignore[assignment]

try:
    from langfuse import Langfuse
except ImportError:  # pragma: no cover
    Langfuse = None  # type: ignore[assignment]

from src.observability.config import ObservabilityConfig, get_observability_config
from src.observability.errors import ErrorEvent, record_error
from src.observability.resources import collect_local_resources
from src.observability.tokens import TokenUsage, get_token_tracker

obs_logger = logging.getLogger("vanillarag.observability")

_CURRENT_COLLECTOR: contextvars.ContextVar[Optional["QueryTraceCollector"]] = contextvars.ContextVar(
    "vanillarag_trace_collector", default=None
)
_CURRENT_SPAN_ID: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "vanillarag_span_id", default=None
)

_INIT_LOCK = threading.Lock()
_OTEL_INITIALIZED = False
_LANGFUSE_CLIENT: Any = None
_LANGFUSE_INIT_ATTEMPTED = False


@dataclass
class StageSpanRecord:
    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    stage_name: str
    start_time: str
    end_time: Optional[str] = None
    duration_ms: float = 0.0
    status: str = "ok"
    error: Optional[Dict[str, Any]] = None
    attributes: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class QueryTraceCollector:
    """In-flight collector for one VanillaRAG query trace across all 9 stages."""

    def __init__(self, trace_id: str, config: ObservabilityConfig) -> None:
        self.trace_id = trace_id
        self.config = config
        self.root_span_id = uuid.uuid4().hex[:16]
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.ended_at: Optional[str] = None
        self.stages: List[StageSpanRecord] = []
        self.llm_calls: List[Dict[str, Any]] = []
        self.token_usages: List[TokenUsage] = []
        self.errors: List[ErrorEvent] = []
        self.resources: Dict[str, Any] = {}
        self.remote_resources: Optional[Dict[str, Any]] = None
        self._lock = threading.Lock()

    def add_stage(self, record: StageSpanRecord) -> None:
        with self._lock:
            self.stages.append(record)

    def add_llm_call(self, metrics: Dict[str, Any], token_usage: Optional[TokenUsage] = None) -> None:
        with self._lock:
            self.llm_calls.append(metrics)
            if token_usage is not None:
                self.token_usages.append(token_usage)

    def add_error(self, event: ErrorEvent) -> None:
        with self._lock:
            self.errors.append(event)

    def finalize(self, *, duration_ms: float, status: str) -> Dict[str, Any]:
        self.ended_at = datetime.now(timezone.utc).isoformat()
        token_summary = get_token_tracker().record_query_usage(self.trace_id, self.token_usages)
        payload = {
            "trace_id": self.trace_id,
            "root_span_id": self.root_span_id,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_ms": round(duration_ms, 2),
            "status": status,
            "stages": [s.to_dict() for s in self.stages],
            "llm_calls": self.llm_calls,
            "token_usage": token_summary,
            "resources": {
                "local": self.resources,
                "remote_kaggle": self.remote_resources,
            },
            "errors": [e.to_dict() for e in self.errors],
        }
        _write_structured_log(self.config, payload)
        return payload


def _write_structured_log(config: ObservabilityConfig, payload: Dict[str, Any]) -> None:
    try:
        config.log_file.parent.mkdir(parents=True, exist_ok=True)
        with config.log_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
    except Exception as exc:
        obs_logger.debug("Unable to write observability log: %s", exc)


def _ensure_otel_tracer(config: ObservabilityConfig) -> trace.Tracer:
    global _OTEL_INITIALIZED
    with _INIT_LOCK:
        if not _OTEL_INITIALIZED and config.otel_enabled:
            current_provider = trace.get_tracer_provider()
            if not isinstance(current_provider, TracerProvider):
                resource = Resource.create({"service.name": config.otel_service_name})
                provider = TracerProvider(resource=resource)
                if config.otel_otlp_endpoint and OTLPSpanExporter is not None:
                    try:
                        provider.add_span_processor(
                            SimpleSpanProcessor(OTLPSpanExporter(endpoint=config.otel_otlp_endpoint))
                        )
                    except Exception as exc:
                        obs_logger.warning("OTLP exporter init failed: %s", exc)
                if config.otel_console_export:
                    provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
                trace.set_tracer_provider(provider)
            _OTEL_INITIALIZED = True
    return trace.get_tracer(config.otel_service_name)


def get_langfuse_client(config: Optional[ObservabilityConfig] = None) -> Any:
    """Return initialized Langfuse client if configured and available, else None."""
    global _LANGFUSE_CLIENT, _LANGFUSE_INIT_ATTEMPTED
    cfg = config or get_observability_config()
    if not cfg.enabled or not cfg.langfuse_enabled or Langfuse is None:
        return None
    with _INIT_LOCK:
        if not _LANGFUSE_INIT_ATTEMPTED:
            _LANGFUSE_INIT_ATTEMPTED = True
            try:
                _LANGFUSE_CLIENT = Langfuse(
                    public_key=cfg.langfuse_public_key,
                    secret_key=cfg.langfuse_secret_key,
                    host=cfg.langfuse_host,
                )
            except Exception as exc:
                obs_logger.warning("Langfuse init skipped (%s).", type(exc).__name__)
                _LANGFUSE_CLIENT = None
        return _LANGFUSE_CLIENT


def get_current_trace_id() -> Optional[str]:
    collector = _CURRENT_COLLECTOR.get()
    return collector.trace_id if collector is not None else None


def get_trace_collector() -> Optional[QueryTraceCollector]:
    return _CURRENT_COLLECTOR.get()


@contextmanager
def start_query_trace(
    question: str,
    *,
    config: Optional[ObservabilityConfig] = None,
) -> Iterator[Optional[QueryTraceCollector]]:
    """Create the root OpenTelemetry + Langfuse trace for one VanillaRAG query."""
    cfg = config or get_observability_config()
    if not cfg.enabled:
        yield None
        return

    tracer = _ensure_otel_tracer(cfg)
    lf = get_langfuse_client(cfg)

    with tracer.start_as_current_span("vanillarag.query") as root_span:
        otel_ctx = root_span.get_span_context()
        trace_id = f"{otel_ctx.trace_id:032x}" if otel_ctx and otel_ctx.trace_id else uuid.uuid4().hex
        collector = QueryTraceCollector(trace_id=trace_id, config=cfg)

        q_hash = hashlib.sha256((question or "").encode("utf-8")).hexdigest()[:16]
        root_span.set_attribute("vanillarag.trace_id", trace_id)
        root_span.set_attribute("vanillarag.question_sha256", q_hash)
        root_span.set_attribute("vanillarag.question_chars", len(question or ""))
        if cfg.capture_content:
            root_span.set_attribute("vanillarag.question", question)

        if cfg.resource_monitoring_enabled:
            collector.resources["before"] = collect_local_resources()

        tok_col = _CURRENT_COLLECTOR.set(collector)
        tok_span = _CURRENT_SPAN_ID.set(collector.root_span_id)
        start_perf = time.perf_counter()
        status = "ok"

        lf_cm = (
            lf.start_as_current_observation(
                trace_context={"trace_id": trace_id},
                name="vanillarag.query",
                as_type="chain",
                input=question if cfg.capture_content else {"question_sha256": q_hash, "chars": len(question or "")},
            )
            if lf is not None
            else None
        )

        try:
            if lf_cm is not None:
                with lf_cm:
                    yield collector
            else:
                yield collector
        except Exception as exc:
            status = "error"
            root_span.record_exception(exc)
            root_span.set_status(Status(StatusCode.ERROR, str(exc)))
            record_error(exc, trace_id=trace_id, stage="pipeline", collector=collector)
            raise
        finally:
            if cfg.resource_monitoring_enabled:
                collector.resources["after"] = collect_local_resources()
            duration_ms = (time.perf_counter() - start_perf) * 1000.0
            collector.finalize(duration_ms=duration_ms, status=status)
            if lf is not None:
                try:
                    lf.flush()
                except Exception:
                    pass
            _CURRENT_SPAN_ID.reset(tok_span)
            _CURRENT_COLLECTOR.reset(tok_col)


@contextmanager
def trace_stage(
    stage_name: str,
    *,
    attributes: Optional[Dict[str, Any]] = None,
    as_type: str = "span",
) -> Iterator[Optional[StageSpanRecord]]:
    """Instrument a pipeline stage under the active query trace without duplicating traces."""
    collector = _CURRENT_COLLECTOR.get()
    if collector is None:
        yield None
        return

    cfg = collector.config
    parent_span_id = _CURRENT_SPAN_ID.get()
    span_id = uuid.uuid4().hex[:16]
    record = StageSpanRecord(
        trace_id=collector.trace_id,
        span_id=span_id,
        parent_span_id=parent_span_id,
        stage_name=stage_name,
        start_time=datetime.now(timezone.utc).isoformat(),
        attributes=dict(attributes or {}),
    )

    tracer = _ensure_otel_tracer(cfg)
    lf = get_langfuse_client(cfg)
    tok_span = _CURRENT_SPAN_ID.set(span_id)
    start_perf = time.perf_counter()

    lf_cm = (
        lf.start_as_current_observation(
            trace_context={"trace_id": collector.trace_id},
            name=f"vanillarag.{stage_name}",
            as_type=as_type,
            metadata=record.attributes,
        )
        if lf is not None
        else None
    )

    with tracer.start_as_current_span(f"vanillarag.{stage_name}") as span:
        span.set_attribute("vanillarag.trace_id", collector.trace_id)
        span.set_attribute("vanillarag.stage", stage_name)
        for k, v in record.attributes.items():
            if isinstance(v, (str, int, float, bool)):
                span.set_attribute(f"vanillarag.{k}", v)
        try:
            if lf_cm is not None:
                with lf_cm:
                    yield record
            else:
                yield record
            record.status = "ok"
        except Exception as exc:
            record.status = "error"
            event = record_error(exc, trace_id=collector.trace_id, stage=stage_name, collector=collector)
            record.error = event.to_dict()
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, event.message))
            if lf is not None:
                try:
                    lf.update_current_span(level="ERROR", status_message=event.message)
                except Exception:
                    pass
            raise
        finally:
            record.end_time = datetime.now(timezone.utc).isoformat()
            record.duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)
            for k, v in record.attributes.items():
                if isinstance(v, (str, int, float, bool)):
                    span.set_attribute(f"vanillarag.{k}", v)
            collector.add_stage(record)
            _CURRENT_SPAN_ID.reset(tok_span)
