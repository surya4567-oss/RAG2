"""Unit and integration tests for VanillaRAG observability modules."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.observability.config import ObservabilityConfig
from src.observability.errors import ErrorCategory, classify_error, record_error, sanitize_message
from src.observability.kaggle_collector import build_kaggle_metrics_header, collect_kaggle_server_resources
from src.observability.llm_monitor import monitored_llm_invoke
from src.observability.resources import collect_local_resources, parse_remote_kaggle_headers
from src.observability.tokens import TokenTracker
from src.observability.tracer import start_query_trace, trace_stage


def test_local_resources_psutil_and_graceful_gpu():
    res = collect_local_resources()
    assert "cpu_ram" in res
    assert res["cpu_ram"]["ram_used_mb"] > 0
    assert res["cpu_ram"]["process_rss_mb"] > 0
    assert "gpu" in res
    assert isinstance(res["gpu"]["gpu_available"], bool)


def test_kaggle_collector_header_roundtrip():
    hdrs = build_kaggle_metrics_header(trace_id="abc123", generation_start_perf=0.0, completion_tokens=42, ttft_ms=120.5)
    parsed = parse_remote_kaggle_headers(hdrs)
    assert parsed is not None
    assert parsed["trace_id"] == "abc123"
    assert parsed["completion_tokens"] == 42
    assert parsed["ttft_ms"] == 120.5
    assert "resources" in parsed
    assert collect_kaggle_server_resources()["environment"] == "kaggle"


def test_token_tracker_actual_vs_estimated():
    tracker = TokenTracker()

    actual_resp = SimpleNamespace(
        content="answer text",
        usage_metadata={"input_tokens": 100, "output_tokens": 25, "total_tokens": 125},
        response_metadata={},
    )
    u_actual = tracker.extract_or_estimate(
        response=actual_resp,
        prompt_text="prompt",
        context_text="retrieved context",
        completion_text="answer text",
        model_name="Qwen/Qwen2.5-7B-Instruct",
        duration_seconds=0.5,
    )
    assert u_actual.source == "actual"
    assert u_actual.prompt_tokens == 100
    assert u_actual.completion_tokens == 25
    assert u_actual.total_tokens == 125
    assert u_actual.tokens_per_second == 50.0

    est_resp = SimpleNamespace(content="estimated answer", response_metadata={})
    u_est = tracker.extract_or_estimate(
        response=est_resp,
        prompt_text="some prompt text",
        context_text="some context text",
        completion_text="estimated answer",
        model_name="",
        duration_seconds=1.0,
    )
    assert u_est.source == "estimated"
    assert u_est.total_tokens > 0
    assert u_est.context_tokens > 0


def test_error_classification_and_redaction():
    assert classify_error(RuntimeError("HTTP 429 rate limit exceeded"), stage="llm_generation") == ErrorCategory.HTTP_429
    assert classify_error(RuntimeError("500 Internal Server Error"), stage="llm_generation") == ErrorCategory.HTTP_500
    assert classify_error(RuntimeError("503 Service Unavailable"), stage="llm_generation") == ErrorCategory.HTTP_503
    assert classify_error(TimeoutError("Request timed out"), stage="llm_generation") == ErrorCategory.TIMEOUT
    assert classify_error(RuntimeError("CUDA out of memory"), stage="llm_generation") == ErrorCategory.GPU_OOM
    assert "gsk_" not in sanitize_message("Auth failed with gsk_secret12345")


def test_pipeline_tracing_and_llm_monitor(tmp_path):
    log_path = tmp_path / "obs.jsonl"
    cfg = ObservabilityConfig(
        enabled=True,
        capture_content=False,
        langfuse_enabled=False,
        otel_enabled=True,
        log_file=log_path,
    )

    fake_llm = SimpleNamespace(default_headers={})
    kaggle_hdr = build_kaggle_metrics_header(trace_id="t1", generation_start_perf=0.0, completion_tokens=12, ttft_ms=45.0)
    fake_resp = SimpleNamespace(
        content='{"answer": "ok"}',
        usage_metadata={"input_tokens": 50, "output_tokens": 12, "total_tokens": 62},
        response_metadata={"finish_reason": "stop", "headers": kaggle_hdr, "model_name": "Qwen/Qwen2.5-7B-Instruct"},
    )

    with start_query_trace("What happened in BUG-001?", config=cfg) as col:
        assert col is not None
        for stage in (
            "query_processing",
            "dense_retrieval",
            "sparse_retrieval",
            "rrf_fusion",
            "metadata_filtering",
            "reranking",
            "context_construction",
            "llm_generation",
            "response_processing",
        ):
            with trace_stage(stage):
                if stage == "llm_generation":
                    monitored_llm_invoke(
                        lambda: fake_resp,
                        role="generator",
                        model_name="Qwen/Qwen2.5-7B-Instruct",
                        provider="kaggle",
                        messages=[{"role": "user", "content": "hi"}],
                        context_text="context",
                        llm_obj=fake_llm,
                    )

    assert fake_llm.default_headers["X-Trace-Id"] == col.trace_id
    assert len(col.stages) == 9
    assert all(s.trace_id == col.trace_id for s in col.stages)
    assert len(col.llm_calls) == 1
    assert col.llm_calls[0]["finish_reason"] == "stop"
    assert col.llm_calls[0]["ttft_ms"] == 45.0
    assert log_path.exists()
    written = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
    assert written["trace_id"] == col.trace_id
    assert len(written["stages"]) == 9
