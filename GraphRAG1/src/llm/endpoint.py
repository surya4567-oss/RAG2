"""Centralized async Ollama endpoint client with streaming, retries, disk cache, and LightRAG factory."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import httpx
try:
    import ollama
except ImportError:  # Optional when using LLM_PROVIDER=kaggle
    ollama = None  # type: ignore[assignment]
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RETRYABLE_STATUS_CODES = frozenset({502, 503, 504, 524})


class OllamaUnavailableError(RuntimeError):
    """Raised when OLLAMA_HOST is missing, unreachable, or returns repeated gateway errors."""


@dataclass(slots=True)
class OllamaSettings:
    host: str
    raw_host: str
    model: str
    num_ctx: int
    temperature: float
    seed: int
    timeout_seconds: float
    max_retries: int
    cache_dir: Path
    provider: str = "ollama"
    api_key: str = "EMPTY"

    @classmethod
    def from_env(cls) -> "OllamaSettings":
        load_dotenv(PROJECT_ROOT / ".env")
        provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
        if provider in {"kaggle", "colab", "openai", "remote"}:
            provider = "kaggle"
            raw_host = os.getenv("KAGGLE_LLM_BASE_URL", "").strip().strip('"').strip("'")
            normalized_host = _normalize_openai_base_url(raw_host)
            model = os.getenv("KAGGLE_LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct").strip()
            api_key = os.getenv("KAGGLE_LLM_API_KEY", "EMPTY").strip() or "EMPTY"
        else:
            provider = "ollama"
            raw_host = os.getenv("OLLAMA_HOST", "").strip().strip('"').strip("'")
            normalized_host = _normalize_ollama_host(raw_host)
            model = os.getenv("OLLAMA_MODEL", "qwen2.5:14b-instruct-q4_K_M").strip()
            api_key = "EMPTY"
        proc_raw = Path(os.getenv("PROCESSED_DIR", "./processed"))
        proc_dir = proc_raw.resolve() if proc_raw.is_absolute() else (PROJECT_ROOT / proc_raw).resolve()
        return cls(
            host=normalized_host,
            raw_host=raw_host,
            model=model,
            num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "32768")),
            temperature=float(os.getenv("OLLAMA_TEMPERATURE", "0.0")),
            seed=int(os.getenv("OLLAMA_SEED", "42")),
            timeout_seconds=float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "180.0")),
            max_retries=int(os.getenv("OLLAMA_MAX_RETRIES", "4")),
            cache_dir=proc_dir / "llm_cache",
            provider=provider,
            api_key=api_key,
        )


def _normalize_ollama_host(host: str) -> str:
    """Strip trailing slashes and '/v1' OpenAI-compat suffix for Ollama's native API."""
    cleaned = host.strip().rstrip("/")
    if cleaned.endswith("/v1"):
        cleaned = cleaned[:-3].rstrip("/")
    return cleaned


def _normalize_openai_base_url(url: str) -> str:
    """Normalize an OpenAI-compatible base URL so it ends with '/v1'."""
    cleaned = url.strip().rstrip("/")
    if cleaned and not cleaned.endswith("/v1"):
        cleaned = f"{cleaned}/v1"
    return cleaned


def _require_host(settings: OllamaSettings) -> None:
    if not settings.host:
        if settings.provider == "kaggle":
            raise OllamaUnavailableError(
                "KAGGLE_LLM_BASE_URL is empty in .env — start the Kaggle notebook and update KAGGLE_LLM_BASE_URL."
            )
        raise OllamaUnavailableError(
            "OLLAMA_HOST is empty in .env — start the Kaggle notebook and update OLLAMA_HOST."
        )


def _is_retryable_error(exc: Exception) -> bool:
    if ollama is not None and isinstance(exc, ollama.ResponseError):
        return exc.status_code in RETRYABLE_STATUS_CODES
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in RETRYABLE_STATUS_CODES
    if isinstance(
        exc,
        (
            httpx.ConnectError,
            httpx.ConnectTimeout,
            httpx.ReadTimeout,
            httpx.RemoteProtocolError,
            httpx.TransportError,
            ConnectionError,
            TimeoutError,
        ),
    ):
        return True
    msg = str(exc).lower()
    return any(code in msg for code in ("502", "503", "524", "timed out", "connection"))


def _compute_cache_key(
    *,
    model: str,
    prompt_version: str,
    messages: list[dict[str, Any]],
    schema: dict[str, Any] | str | None,
    temperature: float,
    seed: int,
    num_ctx: int,
    max_tokens: int | None,
) -> str:
    payload = {
        "model": model,
        "prompt_version": prompt_version,
        "messages": messages,
        "schema": schema,
        "temperature": temperature,
        "seed": seed,
        "num_ctx": num_ctx,
        "max_tokens": max_tokens,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class OllamaEndpoint:
    """Async client for remote Ollama or OpenAI-compatible Kaggle LLM with caching and retries."""

    def __init__(self, settings: OllamaSettings | None = None) -> None:
        self.settings = settings or OllamaSettings.from_env()

    def _resolve_host(self, host: str | None = None) -> str:
        if host:
            return (
                _normalize_openai_base_url(host)
                if self.settings.provider == "kaggle"
                else _normalize_ollama_host(host)
            )
        return self.settings.host

    def _openai_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.settings.api_key or 'EMPTY'}",
            "ngrok-skip-browser-warning": "true",
            "Content-Type": "application/json",
        }

    @staticmethod
    def _openai_response_format(schema: dict[str, Any] | str | None) -> dict[str, Any] | None:
        if schema is None:
            return None
        if schema == "json":
            return {"type": "json_object"}
        if isinstance(schema, dict):
            return {
                "type": "json_schema",
                "json_schema": {"name": "prism_response", "schema": schema, "strict": True},
            }
        return None

    def _make_client(self, host: str | None = None, timeout: float | None = None) -> Any:
        if ollama is None:
            raise OllamaUnavailableError(
                "The 'ollama' package is not installed. Install it or use LLM_PROVIDER=kaggle."
            )
        resolved_host = self._resolve_host(host)
        if not resolved_host:
            _require_host(self.settings)
        return ollama.AsyncClient(
            host=resolved_host,
            timeout=timeout if timeout is not None else self.settings.timeout_seconds,
        )

    async def _with_retries(self, op_name: str, coro_factory: Callable[[], Any], host: str | None = None) -> Any:
        target_host = self._resolve_host(host)
        last_exc: Exception | None = None
        for attempt in range(1, self.settings.max_retries + 1):
            try:
                return await coro_factory()
            except Exception as exc:
                last_exc = exc
                if not _is_retryable_error(exc) or attempt >= self.settings.max_retries:
                    break
                delay = min(20.0, float(2 ** attempt))
                await asyncio.sleep(delay)

        label = "Kaggle LLM" if self.settings.provider == "kaggle" else "Ollama"
        env_var = "KAGGLE_LLM_BASE_URL" if self.settings.provider == "kaggle" else "OLLAMA_HOST"
        raise OllamaUnavailableError(
            f"{label} {op_name} failed ({type(last_exc).__name__}: {last_exc}). Check the Kaggle server and {env_var}."
        ) from None

    async def list_models(self) -> list[str]:
        """Return model names reported by the remote LLM server."""
        _require_host(self.settings)

        async def _call() -> list[str]:
            if self.settings.provider == "kaggle":
                async with httpx.AsyncClient(timeout=self.settings.timeout_seconds) as client:
                    resp = await client.get(f"{self.settings.host}/models", headers=self._openai_headers())
                    resp.raise_for_status()
                    payload = resp.json()
                return [str(item["id"]) for item in payload.get("data", []) if isinstance(item, dict) and item.get("id")]

            client = self._make_client()
            resp = await client.list()
            models = getattr(resp, "models", None) or resp.get("models", [])
            names: list[str] = []
            for item in models:
                name = getattr(item, "model", None) or (item.get("model") if isinstance(item, dict) else None)
                if name:
                    names.append(str(name))
            return names

        return await self._with_retries("list_models", _call)

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        schema: dict[str, Any] | str | None = None,
        prompt_version: str = "v1",
        temperature: float = 0.0,
        seed: int | None = None,
        num_ctx: int | None = None,
        max_tokens: int | None = None,
        use_cache: bool = True,
        host: str | None = None,
        timeout: float | None = None,
    ) -> str:
        """Run async chat streaming internally (to avoid 100s tunnel idle timeouts) with disk cache."""
        resolved_host = self._resolve_host(host)
        if not resolved_host:
            _require_host(self.settings)

        resolved_seed = self.settings.seed if seed is None else seed
        resolved_ctx = self.settings.num_ctx if num_ctx is None else num_ctx

        cache_file: Path | None = None
        if use_cache:
            cache_key = _compute_cache_key(
                model=self.settings.model,
                prompt_version=prompt_version,
                messages=messages,
                schema=schema,
                temperature=temperature,
                seed=resolved_seed,
                num_ctx=resolved_ctx,
                max_tokens=max_tokens,
            )
            cache_file = self.settings.cache_dir / f"{cache_key}.json"
            if cache_file.exists():
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                return str(cached["response"])

        options: dict[str, Any] = {
            "num_ctx": resolved_ctx,
            "temperature": temperature,
            "seed": resolved_seed,
        }
        if max_tokens is not None:
            options["num_predict"] = max_tokens

        async def _stream_collect() -> str:
            if self.settings.provider == "kaggle":
                payload: dict[str, Any] = {
                    "model": self.settings.model,
                    "messages": messages,
                    "temperature": temperature,
                    "seed": resolved_seed,
                    "stream": True,
                }
                if max_tokens is not None:
                    payload["max_tokens"] = max_tokens
                rf = self._openai_response_format(schema)
                if rf is not None:
                    payload["response_format"] = rf

                parts: list[str] = []
                req_timeout = timeout if timeout is not None else self.settings.timeout_seconds
                async with httpx.AsyncClient(timeout=req_timeout) as client:
                    async with client.stream(
                        "POST",
                        f"{resolved_host}/chat/completions",
                        headers=self._openai_headers(),
                        json=payload,
                    ) as resp:
                        if resp.status_code >= 400:
                            body = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                            raise httpx.HTTPStatusError(
                                f"HTTP {resp.status_code}: {body}",
                                request=resp.request,
                                response=resp,
                            )
                        async for line in resp.aiter_lines():
                            if not line:
                                continue
                            data_str = line[6:].strip() if line.startswith("data: ") else line.strip()
                            if not data_str or data_str == "[DONE]":
                                if data_str == "[DONE]":
                                    break
                                continue
                            chunk = json.loads(data_str)
                            choices = chunk.get("choices") or []
                            if not choices:
                                continue
                            delta = choices[0].get("delta") or choices[0].get("message") or {}
                            content = delta.get("content")
                            if content:
                                parts.append(str(content))
                return "".join(parts)

            client = self._make_client(host=resolved_host, timeout=timeout)
            parts = []
            stream_iter = await client.chat(
                model=self.settings.model,
                messages=messages,
                stream=True,
                format=schema,
                options=options,
            )
            async for chunk in stream_iter:
                msg = getattr(chunk, "message", None)
                content = getattr(msg, "content", None) if msg is not None else None
                if content is None and isinstance(chunk, dict):
                    content = chunk.get("message", {}).get("content")
                if content:
                    parts.append(str(content))
            return "".join(parts)

        text = await self._with_retries("chat", _stream_collect, host=resolved_host)

        if schema is not None and text.strip():
            # Validate JSON output before caching so invalid responses aren't persisted
            json.loads(text)

        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_file.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps(
                    {
                        "model": self.settings.model,
                        "prompt_version": prompt_version,
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "response": text,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            tmp.replace(cache_file)

        return text

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        schema: dict[str, Any] | str | None = None,
        temperature: float = 0.0,
        seed: int | None = None,
        num_ctx: int | None = None,
        max_tokens: int | None = None,
        host: str | None = None,
        timeout: float | None = None,
    ) -> AsyncIterator[str]:
        """Yield streamed response tokens directly (for LightRAG stream=True calls)."""
        resolved_host = self._resolve_host(host)
        if not resolved_host:
            _require_host(self.settings)
        resolved_seed = self.settings.seed if seed is None else seed
        resolved_ctx = self.settings.num_ctx if num_ctx is None else num_ctx

        if self.settings.provider == "kaggle":
            payload: dict[str, Any] = {
                "model": self.settings.model,
                "messages": messages,
                "temperature": temperature,
                "seed": resolved_seed,
                "stream": True,
            }
            if max_tokens is not None:
                payload["max_tokens"] = max_tokens
            rf = self._openai_response_format(schema)
            if rf is not None:
                payload["response_format"] = rf

            req_timeout = timeout if timeout is not None else self.settings.timeout_seconds
            try:
                async with httpx.AsyncClient(timeout=req_timeout) as client:
                    async with client.stream(
                        "POST",
                        f"{resolved_host}/chat/completions",
                        headers=self._openai_headers(),
                        json=payload,
                    ) as resp:
                        if resp.status_code >= 400:
                            body = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                            raise httpx.HTTPStatusError(
                                f"HTTP {resp.status_code}: {body}",
                                request=resp.request,
                                response=resp,
                            )
                        async for line in resp.aiter_lines():
                            if not line:
                                continue
                            data_str = line[6:].strip() if line.startswith("data: ") else line.strip()
                            if not data_str or data_str == "[DONE]":
                                if data_str == "[DONE]":
                                    break
                                continue
                            chunk = json.loads(data_str)
                            choices = chunk.get("choices") or []
                            if not choices:
                                continue
                            delta = choices[0].get("delta") or choices[0].get("message") or {}
                            content = delta.get("content")
                            if content:
                                yield str(content)
            except (httpx.HTTPError, ConnectionError, TimeoutError) as exc:
                raise OllamaUnavailableError(f"Kaggle LLM answer stream failed ({type(exc).__name__}).") from None
            return

        options: dict[str, Any] = {
            "num_ctx": resolved_ctx,
            "temperature": temperature,
            "seed": resolved_seed,
        }
        if max_tokens is not None:
            options["num_predict"] = max_tokens

        stream_errors: tuple[type[BaseException], ...] = (httpx.HTTPError, ConnectionError, TimeoutError)
        if ollama is not None:
            stream_errors = (ollama.ResponseError, *stream_errors)
        client = self._make_client(host=resolved_host, timeout=timeout)
        try:
            stream_iter = await client.chat(
                model=self.settings.model, messages=messages, stream=True, format=schema, options=options,
            )
            async for chunk in stream_iter:
                msg = getattr(chunk, "message", None)
                content = getattr(msg, "content", None) if msg is not None else None
                if content is None and isinstance(chunk, dict):
                    content = chunk.get("message", {}).get("content")
                if content:
                    yield str(content)
        except stream_errors as exc:
            # A partial stream must never be replayed as though it were a new answer.
            raise OllamaUnavailableError(f"Ollama answer stream failed ({type(exc).__name__}).") from None


def build_lightrag_llm(
    settings: OllamaSettings | None = None,
    *,
    use_cache: bool = True,
    max_tokens: int | None = None,
) -> tuple[Callable[..., Any], dict[str, Any]]:
    """Factory returning LightRAG (llm_model_func, llm_model_kwargs) routed through OllamaEndpoint."""
    resolved = settings or OllamaSettings.from_env()
    endpoint = OllamaEndpoint(resolved)

    llm_model_kwargs: dict[str, Any] = {
        "host": resolved.host,
        "options": {"num_ctx": resolved.num_ctx},
        "timeout": resolved.timeout_seconds,
    }

    async def _lightrag_llm_func(
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list[dict[str, str]] | None = None,
        enable_cot: bool = False,
        keyword_extraction: bool = False,
        entity_extraction: bool = False,
        token_tracker: Any | None = None,
        **kwargs: Any,
    ) -> str | AsyncIterator[str]:
        # Consume LightRAG-internal kwargs cleanly before forwarding
        kwargs.pop("hashing_kv", None)
        stream = bool(kwargs.pop("stream", False))
        requested_tokens = kwargs.pop("max_tokens", None)
        response_format = kwargs.pop("response_format", None)
        host = kwargs.pop("host", resolved.host)
        timeout = kwargs.pop("timeout", resolved.timeout_seconds)
        options = dict(kwargs.pop("options", {}) or {})
        num_ctx = int(options.get("num_ctx", resolved.num_ctx))
        temperature = float(options.get("temperature", resolved.temperature))
        seed = int(options.get("seed", resolved.seed))
        generation_limit = requested_tokens if requested_tokens is not None else options.get("num_predict", max_tokens)

        schema: dict[str, Any] | str | None = kwargs.pop("format", None)
        if schema is None:
            if isinstance(response_format, dict):
                rf_type = response_format.get("type")
                if rf_type == "json_object":
                    schema = "json"
                elif rf_type == "json_schema" and "json_schema" in response_format:
                    schema = response_format["json_schema"].get("schema")
            elif keyword_extraction or entity_extraction:
                schema = "json"

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if history_messages:
            messages.extend(history_messages)
        messages.append({"role": "user", "content": prompt})

        if stream:
            return endpoint.stream_chat(
                messages,
                schema=schema,
                temperature=temperature,
                seed=seed,
                num_ctx=num_ctx,
                max_tokens=generation_limit,
                host=host,
                timeout=timeout,
            )

        return await endpoint.chat(
            messages,
            schema=schema,
            prompt_version="lightrag_v1",
            temperature=temperature,
            seed=seed,
            num_ctx=num_ctx,
            max_tokens=generation_limit,
            use_cache=use_cache,
            host=host,
            timeout=timeout,
        )

    return _lightrag_llm_func, llm_model_kwargs


def main() -> int:
    async def _smoke() -> int:
        ep = OllamaEndpoint()
        print(f"Endpoint host (normalized): {ep.settings.host}")
        print(f"Configured model: {ep.settings.model}, num_ctx={ep.settings.num_ctx}")
        models = await ep.list_models()
        print(f"Remote models ({len(models)}): {models}")
        reply = await ep.chat(
            [{"role": "user", "content": "Reply with exactly OK."}],
            prompt_version="endpoint_smoke_v1",
        )
        print(f"Smoke chat reply: {reply!r}")
        # Second identical call should hit processed/llm_cache/
        reply_cached = await ep.chat(
            [{"role": "user", "content": "Reply with exactly OK."}],
            prompt_version="endpoint_smoke_v1",
        )
        print(f"Cached chat reply: {reply_cached!r}")
        _, lr_kwargs = build_lightrag_llm(ep.settings)
        print("LightRAG llm_model_kwargs:", lr_kwargs)
        return 0

    return asyncio.run(_smoke())


if __name__ == "__main__":
    raise SystemExit(main())
