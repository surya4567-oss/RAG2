"""FastAPI backend serving the Hybrid RAG Chat API and Observability telemetry API."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
VANILLA_DIR = ROOT_DIR / "VanillaRAG"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(VANILLA_DIR) not in sys.path:
    sys.path.insert(0, str(VANILLA_DIR))

from hybrid_rag.config import CONFIDENCE_THRESHOLD, KAGGLE_LLM_BASE_URL, KAGGLE_LLM_MODEL
from hybrid_rag.workflow import HybridRAGWorkflow

# Import VanillaRAG observability helpers safely
from src.observability.config import get_observability_config
from src.observability.resources import collect_local_resources, fetch_remote_kaggle_metrics

@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.getenv("PREWARM_ON_STARTUP", "true").lower() in {"1", "true", "yes"}:
        try:
            wf = await _get_workflow()
            await wf.initialize()
        except Exception:
            pass
    yield


app = FastAPI(
    title="Hybrid RAG & Observability API",
    version="1.0.0",
    description="Backend API for Hybrid RAG (VanillaRAG + GraphRAG1) Chat and Observability.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_WORKFLOW: Optional[HybridRAGWorkflow] = None
_WORKFLOW_LOCK = asyncio.Lock()


async def _get_workflow() -> HybridRAGWorkflow:
    global _WORKFLOW
    async with _WORKFLOW_LOCK:
        if _WORKFLOW is None:
            _WORKFLOW = HybridRAGWorkflow()
        return _WORKFLOW


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User question for Hybrid RAG.")


def _read_observability_traces(limit: int = 200) -> List[Dict[str, Any]]:
    cfg = get_observability_config()
    log_path = cfg.log_file
    if not log_path.exists():
        return []
    traces: List[Dict[str, Any]] = []
    with log_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                traces.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return traces[-limit:]


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model": KAGGLE_LLM_MODEL,
        "endpoint": KAGGLE_LLM_BASE_URL,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "workflow_initialized": bool(_WORKFLOW and _WORKFLOW._initialized),
    }


@app.post("/api/chat")
async def chat(req: ChatRequest) -> Dict[str, Any]:
    question = req.query.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    try:
        workflow = await _get_workflow()
        result = await workflow.run(question)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from None

    # Attach latest trace_id if a trace was recorded for this query
    traces = _read_observability_traces(limit=5)
    latest_trace_id = traces[-1].get("trace_id") if traces else None

    return {
        "query": result.get("query"),
        "answer": result.get("answer"),
        "route_chosen": result.get("route_chosen"),
        "threshold_matched": result.get("threshold_matched"),
        "escalated_to_graph": result.get("escalated_to_graph"),
        "confidence_score": result.get("confidence_score"),
        "top_evidence": result.get("top_evidence", []),
        "trace": result.get("trace", {}),
        "trace_id": latest_trace_id,
    }


@app.get("/api/observability/summary")
async def observability_summary(limit: int = 50) -> Dict[str, Any]:
    traces = _read_observability_traces(limit=max(1, min(limit, 500)))
    total = len(traces)
    error_traces = sum(1 for t in traces if t.get("status") == "error" or (t.get("errors") or []))
    ok_traces = total - error_traces
    durations = [float(t.get("duration_ms") or 0.0) for t in traces if t.get("duration_ms") is not None]
    avg_duration_ms = round(sum(durations) / len(durations), 2) if durations else 0.0

    # Stage latency aggregation
    stage_buckets: Dict[str, List[float]] = defaultdict(list)
    stage_errors: Counter[str] = Counter()
    for t in traces:
        for s in t.get("stages") or []:
            name = s.get("stage_name", "unknown")
            stage_buckets[name].append(float(s.get("duration_ms") or 0.0))
            if s.get("status") == "error":
                stage_errors[name] += 1

    stage_stats = [
        {
            "stage": name,
            "count": len(vals),
            "avg_ms": round(sum(vals) / len(vals), 2),
            "max_ms": round(max(vals), 2),
            "error_count": stage_errors.get(name, 0),
        }
        for name, vals in stage_buckets.items()
    ]

    # Token & LLM aggregation
    token_timeseries: List[Dict[str, Any]] = []
    llm_calls_flat: List[Dict[str, Any]] = []
    http_status_counts: Counter[str] = Counter()
    tps_values: List[float] = []
    total_tokens_sum = 0

    for t in traces:
        tu = (t.get("token_usage") or {}).get("query_usage") or {}
        tot = int(tu.get("total_tokens") or 0)
        total_tokens_sum += tot
        token_timeseries.append(
            {
                "timestamp": tu.get("timestamp") or t.get("started_at"),
                "trace_id": t.get("trace_id"),
                "prompt_tokens": int(tu.get("prompt_tokens") or 0),
                "context_tokens": int(tu.get("context_tokens") or 0),
                "completion_tokens": int(tu.get("completion_tokens") or 0),
                "total_tokens": tot,
                "source": tu.get("source") or "none",
            }
        )
        for call in t.get("llm_calls") or []:
            llm_calls_flat.append({"trace_id": t.get("trace_id"), **call})
            code = call.get("http_status_code")
            if code is not None:
                http_status_counts[str(code)] += 1
            if call.get("tokens_per_second") is not None:
                tps_values.append(float(call["tokens_per_second"]))

    # Error aggregation
    error_categories: Counter[str] = Counter()
    recent_errors: List[Dict[str, Any]] = []
    for t in traces:
        for err in t.get("errors") or []:
            error_categories[err.get("category", "unexpected_exception")] += 1
            recent_errors.append(err)

    cfg = get_observability_config()
    live_local = collect_local_resources() if cfg.resource_monitoring_enabled else {}
    live_remote = (
        fetch_remote_kaggle_metrics(cfg.kaggle_metrics_url)
        if cfg.kaggle_metrics_url
        else (traces[-1].get("resources") or {}).get("remote_kaggle") if traces else None
    )

    return {
        "overview": {
            "total_traces": total,
            "ok_count": ok_traces,
            "error_count": error_traces,
            "error_rate_percent": round((error_traces / total) * 100.0, 1) if total else 0.0,
            "avg_duration_ms": avg_duration_ms,
            "total_tokens": total_tokens_sum,
            "avg_tokens_per_query": round(total_tokens_sum / total, 1) if total else 0.0,
            "avg_tokens_per_sec": round(sum(tps_values) / len(tps_values), 2) if tps_values else None,
        },
        "stage_stats": stage_stats,
        "token_timeseries": token_timeseries[-30:],
        "llm_calls": list(reversed(llm_calls_flat[-50:])),
        "http_status_counts": dict(http_status_counts),
        "error_categories": dict(error_categories),
        "recent_errors": list(reversed(recent_errors[-50:])),
        "live_resources": {
            "local": live_local,
            "remote_kaggle": live_remote,
        },
        "traces": list(reversed(traces[-30:])),
    }


@app.get("/api/observability/traces/{trace_id}")
async def get_trace(trace_id: str) -> Dict[str, Any]:
    traces = _read_observability_traces(limit=500)
    for t in reversed(traces):
        if t.get("trace_id") == trace_id:
            return t
    raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found.")
