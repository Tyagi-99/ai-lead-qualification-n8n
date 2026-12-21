"""WhatsApp Business Cloud API client for sales alerts and lead follow-ups.

Uses only the Python standard library (urllib.request) with injectable
transport, sleep, and clock functions. Transient HTTP 408/429/5xx and network
errors are retried with exponential backoff.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from src.scorer import ScoreResult

DEFAULT_GRAPH_BASE_URL = "https://graph.facebook.com"
DEFAULT_API_VERSION = "v21.0"
RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
ALERT_LABELS = frozenset({"hot", "warm"})

_NON_DIGIT_RE = re.compile(r"\D+")

TransportFn = Callable[[urllib.request.Request, float], tuple[int, Mapping[str, str], bytes]]


class WhatsAppError(RuntimeError):
    """Raised when a WhatsApp Cloud API request fails after retries."""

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
class WhatsAppConfig:
    access_token: str
    phone_number_id: str
    alert_recipient: str
    api_version: str = DEFAULT_API_VERSION
    base_url: str = DEFAULT_GRAPH_BASE_URL
    timeout_s: float = 15.0
    max_retries: int = 2
    backoff_s: float = 0.5

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "WhatsAppConfig":
        source = os.environ if env is None else env
        token = (source.get("WHATSAPP_ACCESS_TOKEN") or "").strip()
        phone_id = (source.get("WHATSAPP_PHONE_NUMBER_ID") or "").strip()
        recipient = (source.get("WHATSAPP_ALERT_RECIPIENT") or "").strip()
        missing = [
            name
            for name, val in (
                ("WHATSAPP_ACCESS_TOKEN", token),
                ("WHATSAPP_PHONE_NUMBER_ID", phone_id),
                ("WHATSAPP_ALERT_RECIPIENT", recipient),
            )
            if not val
        ]
        if missing:
            raise ValueError(f"Missing required WhatsApp env vars: {', '.join(missing)}")
        api_version = (source.get("WHATSAPP_API_VERSION") or DEFAULT_API_VERSION).strip() or DEFAULT_API_VERSION
        base_url = (source.get("WHATSAPP_BASE_URL") or DEFAULT_GRAPH_BASE_URL).strip() or DEFAULT_GRAPH_BASE_URL
        return cls(
            access_token=token,
            phone_number_id=phone_id,
            alert_recipient=normalize_phone(recipient),
            api_version=api_version,
            base_url=base_url.rstrip("/"),
        )


@dataclass(frozen=True)
class MessageDelivery:
    to: str
    message_id: str
    attempts: int


@dataclass(frozen=True)
class WhatsAppDispatchResult:
    skipped: bool
    alert: MessageDelivery | None = None
    followup: MessageDelivery | None = None
    followup_skipped_reason: str | None = None
    latency_ms: int = 0
    reason: str | None = None


def normalize_phone(raw: str) -> str:
    """Normalize a phone number to digits-only international format (8-15 digits)."""
    digits = _NON_DIGIT_RE.sub("", (raw or "").strip())
    if digits.startswith("00"):
        digits = digits[2:]
    if not (8 <= len(digits) <= 15):
        raise ValueError(f"Phone number must have 8-15 digits after normalization, got {len(digits)}")
    return digits


def _default_transport(
    request: urllib.request.Request,
    timeout_s: float,
) -> tuple[int, Mapping[str, str], bytes]:
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read() if exc.fp is not None else b""
        headers = dict(exc.headers.items()) if exc.headers is not None else {}
        return exc.code, headers, body


def _parse_retry_after(headers: Mapping[str, str]) -> float | None:
    for key, value in headers.items():
        if key.lower() == "retry-after":
            try:
                seconds = float(value.strip())
                return seconds if seconds >= 0 else None
            except ValueError:
                return None
    return None


def _enquiry_to_dict(enquiry: Any) -> dict[str, Any]:
    if isinstance(enquiry, Mapping):
        return dict(enquiry)
    out: dict[str, Any] = {}
    for field_name in ("name", "email", "message", "company", "country", "source", "phone"):
        if hasattr(enquiry, field_name):
            out[field_name] = getattr(enquiry, field_name)
    return out


def build_sales_alert_text(
    enquiry: Any,
    score_result: ScoreResult,
    *,
    hubspot_contact_id: str | None = None,
    hubspot_deal_id: str | None = None,
) -> str:
    """Format a concise sales-team WhatsApp alert for a qualified lead."""
    data = _enquiry_to_dict(enquiry)
    name = str(data.get("name") or "Unknown").strip()
    email = str(data.get("email") or "").strip()
    company = str(data.get("company") or "").strip()
    message = str(data.get("message") or "").strip()
    excerpt = message if len(message) <= 240 else f"{message[:237]}..."

    lines = [
        f"[{score_result.label.upper()} LEAD] {name}" + (f" ({company})" if company else ""),
        f"Email: {email}",
    ]
    if hubspot_contact_id:
        lines.append(f"HubSpot Contact: {hubspot_contact_id}")
    if hubspot_deal_id:
        lines.append(f"HubSpot Deal: {hubspot_deal_id}")
    if score_result.reasons:
        lines.append(f"Signals: {'; '.join(score_result.reasons[:3])}")
    if excerpt:
        lines.append(f"Message: {excerpt}")
    return "\n".join(lines)


def build_followup_text(enquiry: Any, score_result: ScoreResult) -> str:
    """Format a short, polite WhatsApp acknowledgement for a qualified enquirer."""
    data = _enquiry_to_dict(enquiry)
    first_name = (str(data.get("name") or "").strip().split() or ["there"])[0]
    if score_result.label == "hot":
        return (
            f"Hi {first_name}, thanks for reaching out. "
            "Our team has received your enquiry and will follow up with you shortly."
        )
    return (
        f"Hi {first_name}, thanks for your enquiry. "
        "We have logged your details and will get back to you within one business day."
    )


def send_text_message(
    to: str,
    body: str,
    config: WhatsAppConfig,
    *,
    transport: TransportFn = _default_transport,
    sleep: Callable[[float], None] = time.sleep,
) -> MessageDelivery:
    """Send a plain-text WhatsApp message via the Meta Graph Cloud API."""
    recipient = normalize_phone(to)
    if not body.strip():
        raise ValueError("WhatsApp message body must not be empty")

    url = f"{config.base_url.rstrip('/')}/{config.api_version}/{config.phone_number_id}/messages"
    payload = {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": recipient,
        "type": "text",
        "text": {"preview_url": False, "body": body},
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {config.access_token}",
        "Content-Type": "application/json",
    }

    max_attempts = max(1, config.max_retries + 1)
    last_error: WhatsAppError | None = None

    for attempt in range(1, max_attempts + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            status, resp_headers, resp_body = transport(req, config.timeout_s)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = WhatsAppError(
                f"WhatsApp network error: {exc}",
                status_code=None,
                retryable=True,
                attempts=attempt,
            )
            if attempt < max_attempts:
                sleep(config.backoff_s * (2 ** (attempt - 1)))
                continue
            raise last_error from exc

        if 200 <= status < 300:
            try:
                parsed = json.loads(resp_body.decode("utf-8"))
                messages = parsed.get("messages") or []
                message_id = str(messages[0]["id"])
            except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
                raise WhatsAppError(
                    f"WhatsApp returned unexpected response payload: {exc}",
                    status_code=status,
                    retryable=False,
                    attempts=attempt,
                ) from exc
            return MessageDelivery(to=recipient, message_id=message_id, attempts=attempt)

        snippet = resp_body.decode("utf-8", errors="replace")[:300].strip()
        retryable = status in RETRYABLE_STATUS_CODES
        last_error = WhatsAppError(
            f"WhatsApp API returned HTTP {status}: {snippet or 'empty body'}",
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


def notify_lead(
    enquiry: Any,
    score_result: ScoreResult,
    config: WhatsAppConfig,
    *,
    hubspot_contact_id: str | None = None,
    hubspot_deal_id: str | None = None,
    send_followup: bool = False,
    transport: TransportFn = _default_transport,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> WhatsAppDispatchResult:
    """Send a sales WhatsApp alert (and optional enquirer follow-up) for hot/warm leads."""
    start = clock()
    if score_result.label not in ALERT_LABELS:
        return WhatsAppDispatchResult(
            skipped=True,
            latency_ms=0,
            reason=f"{score_result.label}_no_alert",
        )

    alert_text = build_sales_alert_text(
        enquiry,
        score_result,
        hubspot_contact_id=hubspot_contact_id,
        hubspot_deal_id=hubspot_deal_id,
    )
    alert = send_text_message(
        config.alert_recipient,
        alert_text,
        config,
        transport=transport,
        sleep=sleep,
    )

    followup: MessageDelivery | None = None
    followup_skipped_reason: str | None = None
    if send_followup:
        data = _enquiry_to_dict(enquiry)
        raw_phone = str(data.get("phone") or "").strip()
        if not raw_phone:
            followup_skipped_reason = "no_phone"
        else:
            try:
                normalized = normalize_phone(raw_phone)
            except ValueError:
                followup_skipped_reason = "invalid_phone"
            else:
                followup = send_text_message(
                    normalized,
                    build_followup_text(enquiry, score_result),
                    config,
                    transport=transport,
                    sleep=sleep,
                )

    latency_ms = max(0, int(round((clock() - start) * 1000)))
    return WhatsAppDispatchResult(
        skipped=False,
        alert=alert,
        followup=followup,
        followup_skipped_reason=followup_skipped_reason,
        latency_ms=latency_ms,
    )
