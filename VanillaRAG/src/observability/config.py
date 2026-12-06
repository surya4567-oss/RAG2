"""Environment-driven configuration for VanillaRAG observability."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ObservabilityConfig:
    """Configuration for tracing, LLM/token monitoring, resources, and error logging."""

    enabled: bool = True
    capture_content: bool = False  # Privacy default: do not store full prompts/docs

    # Langfuse
    langfuse_enabled: bool = False
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = ""

    # OpenTelemetry
    otel_enabled: bool = True
    otel_service_name: str = "vanillarag"
    otel_otlp_endpoint: str = ""
    otel_console_export: bool = False

    # Structured logging
    log_file: Path = PROJECT_ROOT / "logs" / "observability.jsonl"

    # Resource & Remote Kaggle monitoring
    resource_monitoring_enabled: bool = True
    kaggle_metrics_header: str = "X-Kaggle-Metrics"
    kaggle_trace_header: str = "X-Trace-Id"
    kaggle_metrics_url: str = ""

    @classmethod
    def from_env(cls) -> "ObservabilityConfig":
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
        secret_key = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
        host = (
            os.getenv("LANGFUSE_HOST", "").strip()
            or os.getenv("LANGFUSE_BASE_URL", "").strip()
            or "https://cloud.langfuse.com"
        )
        langfuse_default = bool(public_key and secret_key)

        raw_log = os.getenv("OBSERVABILITY_LOG_FILE", "logs/observability.jsonl").strip()
        log_path = Path(raw_log)
        if not log_path.is_absolute():
            log_path = (PROJECT_ROOT / log_path).resolve()

        return cls(
            enabled=_env_bool("OBSERVABILITY_ENABLED", True),
            capture_content=_env_bool("OBSERVABILITY_CAPTURE_CONTENT", False),
            langfuse_enabled=_env_bool("LANGFUSE_ENABLED", langfuse_default) and langfuse_default,
            langfuse_public_key=public_key,
            langfuse_secret_key=secret_key,
            langfuse_host=host,
            otel_enabled=_env_bool("OTEL_ENABLED", True),
            otel_service_name=os.getenv("OTEL_SERVICE_NAME", "vanillarag").strip() or "vanillarag",
            otel_otlp_endpoint=os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip(),
            otel_console_export=_env_bool("OTEL_CONSOLE_EXPORT", False),
            log_file=log_path,
            resource_monitoring_enabled=_env_bool("RESOURCE_MONITORING_ENABLED", True),
            kaggle_metrics_header=os.getenv("KAGGLE_METRICS_HEADER", "X-Kaggle-Metrics").strip(),
            kaggle_trace_header=os.getenv("KAGGLE_TRACE_HEADER", "X-Trace-Id").strip(),
            kaggle_metrics_url=os.getenv("KAGGLE_METRICS_URL", "").strip(),
        )


def get_observability_config() -> ObservabilityConfig:
    """Return a fresh ObservabilityConfig read from environment variables."""
    return ObservabilityConfig.from_env()
