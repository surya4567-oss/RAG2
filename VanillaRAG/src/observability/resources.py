"""CPU, RAM, disk, process, and NVIDIA GPU resource monitoring via psutil and pynvml."""

from __future__ import annotations

import json
import os
import urllib.request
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

_NVML_INITIALIZED: Optional[bool] = None


def _ensure_nvml() -> bool:
    global _NVML_INITIALIZED
    if _NVML_INITIALIZED is not None:
        return _NVML_INITIALIZED
    if pynvml is None:
        _NVML_INITIALIZED = False
        return False
    try:
        pynvml.nvmlInit()
        _NVML_INITIALIZED = pynvml.nvmlDeviceGetCount() > 0
    except Exception:
        _NVML_INITIALIZED = False
    return _NVML_INITIALIZED


def collect_local_resources(disk_path: str = ".") -> Dict[str, Any]:
    """Collect local CPU, RAM, disk, process, and optional NVIDIA GPU metrics."""
    snapshot: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "environment": "local",
    }

    if psutil is not None:
        vm = psutil.virtual_memory()
        disk = psutil.disk_usage(os.path.abspath(disk_path))
        proc = psutil.Process(os.getpid())
        with proc.oneshot():
            mem_info = proc.memory_info()
            proc_cpu = proc.cpu_percent(interval=None)
        snapshot["cpu_ram"] = {
            "cpu_percent": psutil.cpu_percent(interval=None),
            "ram_percent": vm.percent,
            "ram_used_mb": round(vm.used / (1024 * 1024), 2),
            "ram_available_mb": round(vm.available / (1024 * 1024), 2),
            "process_rss_mb": round(mem_info.rss / (1024 * 1024), 2),
            "process_cpu_percent": proc_cpu,
            "disk_used_gb": round(disk.used / (1024 ** 3), 2),
            "disk_free_gb": round(disk.free / (1024 ** 3), 2),
            "disk_percent": disk.percent,
        }
    else:
        snapshot["cpu_ram"] = {"available": False, "reason": "psutil not installed"}

    if _ensure_nvml():
        try:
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

            snapshot["gpu"] = {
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
            snapshot["gpu"] = {"gpu_available": False, "reason": type(exc).__name__}
    else:
        snapshot["gpu"] = {"gpu_available": False, "reason": "CPU-only or NVML unavailable"}

    return snapshot


def parse_remote_kaggle_headers(
    headers: Optional[Dict[str, Any]],
    header_name: str = "X-Kaggle-Metrics",
) -> Optional[Dict[str, Any]]:
    """Parse JSON resource & generation metrics returned by a Kaggle inference server header."""
    if not headers:
        return None
    for k, v in headers.items():
        if k.lower() == header_name.lower() and v:
            try:
                parsed = json.loads(v)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                return None
    return None


def fetch_remote_kaggle_metrics(
    metrics_url: str,
    *,
    api_key: str = "",
    timeout: float = 3.0,
) -> Optional[Dict[str, Any]]:
    """Optionally poll a Kaggle inference server /metrics endpoint for GPU & CPU telemetry."""
    if not metrics_url:
        return None
    headers = {"ngrok-skip-browser-warning": "true"}
    if api_key and api_key != "EMPTY":
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        req = urllib.request.Request(metrics_url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if 200 <= resp.status < 300:
                payload = json.loads(resp.read().decode("utf-8"))
                return payload if isinstance(payload, dict) else None
    except Exception:
        return None
    return None
