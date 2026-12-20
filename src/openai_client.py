"""OpenAI Chat Completions client for the lead-qualification scoring step.

Uses only the Python standard library (``urllib.request``) so the module has no
third-party runtime dependencies. Transient failures (HTTP 429/5xx, network
timeouts, connection errors) are retried with exponential backoff.

``qualify_with_openai()`` combines the API call with ``src.scorer.qualify()``:
if the API fails or returns unparseable output, it falls back cleanly to the
deterministic rule-based scorer and records the error in the run metadata.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from src.scorer import PROMPT_VERSION, ScoreResult, build_scoring_prompt, qualify

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


class OpenAIScoringError(RuntimeError):
    """Raised when the OpenAI scoring request fails after retries."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
        attempts: int = 1,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.attempts = attempts


@dataclass(frozen=True)
class OpenAIConfig:
    api_key: str
    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL
    timeout_s: float = 20.0
    max_retries: int = 2
    backoff_s: float = 0.5
    temperature: float = 0.0

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "OpenAIConfig":
        source = os.environ if env is None else env
        api_key = (source.get("OPENAI_API_KEY") or "").strip()
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required")
        model = (source.get("OPENAI_MODEL") or DEFAULT_MODEL).strip() or DEFAULT_MODEL
        base_url = (source.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL
        return cls(api_key=api_key, model=model, base_url=base_url.rstrip("/"))


@dataclass(frozen=True)
class RawCompletion:
    content: str
    model: str
    attempts: int
    latency_ms: int
    usage: dict[str, int]


@dataclass(frozen=True)
class QualificationRun:
    result: ScoreResult
    prompt_version: str
    model: str | None
    attempts: int
    latency_ms: int
    usage: dict[str, int]
    fallback_error: str | None = None


TransportFn = Callable[[urllib.request.Request, float], tuple[int, Mapping[str, str], bytes]]


def _default_transport(
    req: urllib.request.Request, timeout_s: float
) -> tuple[int, Mapping[str, str], bytes]:
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, headers, resp.read()
    except urllib.error.HTTPError as exc:
        headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        body = exc.read() if hasattr(exc, "read") else b""
        return exc.code, headers, body


def _parse_retry_after(headers: Mapping[str, str]) -> float | None:
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        value = float(raw.strip())
    except ValueError:
        return None
    return max(0.0, value)


def _extract_content(payload: Mapping[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise OpenAIScoringError("OpenAI response missing choices")
    message = choices[0].get("message") if isinstance(choices[0], Mapping) else None
    content = message.get("content") if isinstance(message, Mapping) else None
    if not isinstance(content, str) or not content.strip():
        raise OpenAIScoringError("OpenAI response missing message content")
    return content


def _extract_usage(payload: Mapping[str, Any]) -> dict[str, int]:
    raw_usage = payload.get("usage")
    if not isinstance(raw_usage, Mapping):
        return {}
    usage: dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        val = raw_usage.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            usage[key] = val
    return usage


def request_completion(
    enquiry: Any,
    config: OpenAIConfig,
    *,
    transport: TransportFn = _default_transport,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> RawCompletion:
    """Call OpenAI Chat Completions with retry/backoff for transient failures."""
    if not config.api_key.strip():
        raise ValueError("OpenAIConfig.api_key must be non-empty")

    url = f"{config.base_url.rstrip('/')}/chat/completions"
    body = json.dumps(
        {
            "model": config.model,
            "temperature": config.temperature,
            "response_format": {"type": "json_object"},
            "messages": build_scoring_prompt(enquiry),
        }
    ).encode("utf-8")

    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
    }

    max_attempts = max(1, config.max_retries + 1)
    start = clock()
    last_error: OpenAIScoringError | None = None

    for attempt in range(1, max_attempts + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            status, resp_headers, resp_bytes = transport(req, config.timeout_s)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = OpenAIScoringError(
                f"Network error calling OpenAI: {exc}",
                retryable=True,
                attempts=attempt,
            )
            if attempt < max_attempts:
                sleep(config.backoff_s * (2 ** (attempt - 1)))
                continue
            raise last_error from exc

        if 200 <= status < 300:
            try:
                payload = json.loads(resp_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise OpenAIScoringError(
                    f"OpenAI returned invalid JSON: {exc}",
                    status_code=status,
                    retryable=False,
                    attempts=attempt,
                ) from exc
            if not isinstance(payload, Mapping):
                raise OpenAIScoringError(
                    "OpenAI response root must be a JSON object",
                    status_code=status,
                    retryable=False,
                    attempts=attempt,
                )
            content = _extract_content(payload)
            latency_ms = max(0, int(round((clock() - start) * 1000)))
            model_name = payload.get("model")
            return RawCompletion(
                content=content,
                model=model_name if isinstance(model_name, str) and model_name else config.model,
                attempts=attempt,
                latency_ms=latency_ms,
                usage=_extract_usage(payload),
            )

        snippet = resp_bytes.decode("utf-8", errors="replace").strip()[:200]
        retryable = status in RETRYABLE_STATUS_CODES
        last_error = OpenAIScoringError(
            f"OpenAI API returned HTTP {status}: {snippet or 'empty body'}",
            status_code=status,
            retryable=retryable,
            attempts=attempt,
        )
        if retryable and attempt < max_attempts:
            retry_after = _parse_retry_after(resp_headers)
            delay = retry_after if retry_after is not None else config.backoff_s * (2 ** (attempt - 1))
            sleep(delay)
            continue
        raise last_error

    assert last_error is not None
    raise last_error


def qualify_with_openai(
    enquiry: Any,
    config: OpenAIConfig,
    *,
    transport: TransportFn = _default_transport,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> QualificationRun:
    """Score an enquiry with OpenAI, falling back to rules on API/parse failure."""
    start = clock()
    try:
        completion = request_completion(
            enquiry,
            config,
            transport=transport,
            sleep=sleep,
            clock=clock,
        )
    except OpenAIScoringError as exc:
        fallback = qualify(enquiry, model_output=None)
        latency_ms = max(0, int(round((clock() - start) * 1000)))
        return QualificationRun(
            result=ScoreResult(
                label=fallback.label,
                reasons=(*fallback.reasons, f"openai_fallback: {exc}"),
                method=fallback.method,
            ),
            prompt_version=PROMPT_VERSION,
            model=config.model,
            attempts=exc.attempts,
            latency_ms=latency_ms,
            usage={},
            fallback_error=str(exc),
        )

    scored = qualify(enquiry, model_output=completion.content)
    return QualificationRun(
        result=scored,
        prompt_version=PROMPT_VERSION,
        model=completion.model,
        attempts=completion.attempts,
        latency_ms=completion.latency_ms,
        usage=completion.usage,
        fallback_error=None,
    )
