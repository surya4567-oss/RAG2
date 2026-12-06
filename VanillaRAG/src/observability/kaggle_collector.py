"""Drop-in resource & inference telemetry collector for the remote Kaggle LLM server.

Copy or import this module in your Kaggle FastAPI/vLLM notebook server to:
1. Read the incoming `X-Trace-Id` header from VanillaRAG for end-to-end correlation.
2. Collect Kaggle GPU (VRAM, utilization, temperature, power) via pynvml and CPU/RAM via psutil.
3. Measure server-side generation latency and tokens/sec, and return them via `X-Kaggle-Metrics`
   response headers and an optional `GET /metrics` endpoint.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]

try:
    import pynvml
except ImportError:  # pragma: no cover
    pynvml = None  # type: ignore[assignment]


def collect_kaggle_server_resources() -> Dict[str, Any]:
    """Collect Kaggle container CPU, RAM, and NVIDIA GPU metrics."""
    data: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "environment": "kaggle",
    }
    if psutil is not None:
        vm = psutil.virtual_memory()
        data["cpu_ram"] = {
            "cpu_percent": psutil.cpu_percent(interval=None),
            "ram_percent": vm.percent,
            "ram_used_mb": round(vm.used / (1024 * 1024), 2),
            "ram_available_mb": round(vm.available / (1024 * 1024), 2),
        }
    if pynvml is not None:
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            try:
                temp_c = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            except Exception:
                temp_c = None
            try:
                power_w = round(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0, 2)
            except Exception:
                power_w = None
            data["gpu"] = {
                "gpu_available": True,
                "gpu_name": str(name),
                "gpu_util_percent": float(util.gpu),
                "gpu_memory_util_percent": float(util.memory),
                "vram_total_mb": round(mem.total / (1024 * 1024), 2),
                "vram_used_mb": round(mem.used / (1024 * 1024), 2),
                "vram_free_mb": round(mem.free / (1024 * 1024), 2),
                "temperature_c": temp_c,
                "power_watts": power_w,
            }
        except Exception as exc:
            data["gpu"] = {"gpu_available": False, "reason": type(exc).__name__}
    return data


def build_kaggle_metrics_header(
    *,
    trace_id: str,
    generation_start_perf: float,
    completion_tokens: int = 0,
    ttft_ms: Optional[float] = None,
) -> Dict[str, str]:
    """Build the `X-Kaggle-Metrics` HTTP header dict for FastAPI/Starlette responses."""
    gen_ms = round((time.perf_counter() - generation_start_perf) * 1000.0, 2)
    payload: Dict[str, Any] = {
        "trace_id": trace_id,
        "generation_latency_ms": gen_ms,
        "ttft_ms": ttft_ms,
        "completion_tokens": completion_tokens,
        "resources": collect_kaggle_server_resources(),
    }
    return {"X-Kaggle-Metrics": json.dumps(payload)}
