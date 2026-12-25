"""Error alert dispatcher for partial and failed lead-qualification runs.

Sends structured notifications to Slack, Discord, or a generic JSON webhook
whenever ``process_enquiry`` records downstream errors (OpenAI fallback,
HubSpot sync failure, or WhatsApp delivery failure).

Uses only the Python standard library (``urllib.request``) with injectable
transport and sleep functions for deterministic testing. Raw enquiry emails
are never included in alert payloads — only ``masked_email`` and ``run_id``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from src.run_log import RunRecord

SUPPORTED_FORMATS = frozenset({"json", "slack", "discord"})
RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})

TransportFn = Callable[[urllib.request.Request, float], tuple[int, Mapping[str, str], bytes]]


class AlertError(RuntimeError):
    """Raised when an error alert webhook fails after retries."""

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
class AlertConfig:
    webhook_url: str
    fmt: str = "json"
    secret: str | None = None
    timeout_s: float = 10.0
    max_retries: int = 2
    backoff_s: float = 0.5

    def __post_init__(self) -> None:
        url = self.webhook_url.strip()
        if not url or not (url.startswith("http://") or url.startswith("https://")):
            raise ValueError("webhook_url must start with http:// or https://")
        if self.fmt not in SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported alert format {self.fmt!r}; expected one of {sorted(SUPPORTED_FORMATS)}"
            )
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "AlertConfig | None":
        """Build an AlertConfig from env vars, returning None if ALERT_WEBHOOK_URL is unset."""
        source = os.environ if env is None else env
        url = (source.get("ALERT_WEBHOOK_URL") or "").strip()
        if not url:
            return None
        fmt = (source.get("ALERT_WEBHOOK_FORMAT") or "json").strip().lower() or "json"
        secret = (source.get("ALERT_WEBHOOK_SECRET") or "").strip() or None
        timeout_s = float((source.get("ALERT_TIMEOUT_S") or "10.0").strip())
        max_retries = int((source.get("ALERT_MAX_RETRIES") or "2").strip())
        return cls(
            webhook_url=url,
            fmt=fmt,
            secret=secret,
            timeout_s=timeout_s,
            max_retries=max_retries,
        )


@dataclass(frozen=True)
class AlertDelivery:
    status_code: int
    attempts: int
    fmt: str


def _default_transport(req: urllib.request.Request, timeout_s: float) -> tuple[int, Mapping[str, str], bytes]:
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status), dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read() if exc.fp is not None else b""
        headers = dict(exc.headers.items()) if exc.headers is not None else {}
        return int(exc.code), headers, body


def format_error_alert(record: RunRecord, fmt: str = "json") -> dict[str, Any]:
    """Format a ``RunRecord`` into a Slack, Discord, or generic JSON webhook payload."""
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported alert format {fmt!r}")

    error_lines = list(record.errors) if record.errors else ["unknown error"]
    summary = (
        f"Lead pipeline {record.status} (run_id={record.run_id}, "
        f"label={record.label}, lead={record.masked_email})"
    )

    if fmt == "json":
        return {
            "event": "lead_qualification.run_error",
            "summary": summary,
            "run_id": record.run_id,
            "timestamp_utc": record.timestamp_utc,
            "status": record.status,
            "label": record.label,
            "source": record.source,
            "masked_email": record.masked_email,
            "fallback_used": record.fallback_used,
            "hubspot_status": record.hubspot_status,
            "whatsapp_alert_status": record.whatsapp_alert_status,
            "whatsapp_followup_status": record.whatsapp_followup_status,
            "errors": error_lines,
        }

    if fmt == "slack":
        details = "\n".join(f"• {err}" for err in error_lines)
        return {
            "text": summary,
            "blocks": [
                {
                    "type": "header",
                    "text": {"type": "plain_text", "text": "Lead Qualification Error Alert"},
                },
                {
                    "type": "section",
                    "fields": [
                        {"type": "mrkdwn", "text": f"*Run ID:*\n`{record.run_id}`"},
                        {"type": "mrkdwn", "text": f"*Status:*\n{record.status}"},
                        {"type": "mrkdwn", "text": f"*Label:*\n{record.label}"},
                        {"type": "mrkdwn", "text": f"*Lead:*\n{record.masked_email}"},
                        {"type": "mrkdwn", "text": f"*HubSpot:*\n{record.hubspot_status}"},
                        {"type": "mrkdwn", "text": f"*WhatsApp:*\n{record.whatsapp_alert_status}"},
                    ],
                },
                {
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": f"*Errors:*\n{details}"},
                },
            ],
        }

    # Discord webhook format
    return {
        "content": summary,
        "embeds": [
            {
                "title": "Lead Qualification Error Alert",
                "color": 0xE74C3C,
                "timestamp": record.timestamp_utc,
                "fields": [
                    {"name": "Run ID", "value": f"`{record.run_id}`", "inline": True},
                    {"name": "Status", "value": record.status, "inline": True},
                    {"name": "Label", "value": record.label, "inline": True},
                    {"name": "Lead", "value": record.masked_email, "inline": True},
                    {"name": "HubSpot", "value": record.hubspot_status, "inline": True},
                    {"name": "WhatsApp", "value": record.whatsapp_alert_status, "inline": True},
                    {"name": "Errors", "value": "\n".join(f"- {err}" for err in error_lines), "inline": False},
                ],
            }
        ],
    }


def send_error_alert(
    record: RunRecord,
    config: AlertConfig,
    *,
    transport: TransportFn = _default_transport,
    sleep: Callable[[float], None] = time.sleep,
) -> AlertDelivery:
    """Deliver an error alert for ``record`` with retries on transient failures."""
    payload = format_error_alert(record, fmt=config.fmt)
    body = json.dumps(payload, sort_keys=True).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "User-Agent": "ai-lead-qualification-n8n/1.0",
    }
    if config.secret:
        sig = hmac.new(config.secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
        headers["X-Alert-Signature"] = f"sha256={sig}"

    max_attempts = config.max_retries + 1
    last_error: AlertError | None = None

    for attempt in range(1, max_attempts + 1):
        req = urllib.request.Request(config.webhook_url, data=body, headers=headers, method="POST")
        try:
            status, _resp_headers, resp_body = transport(req, config.timeout_s)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = AlertError(f"Alert webhook network error: {exc}", retryable=True, attempts=attempt)
            if attempt < max_attempts:
                sleep(config.backoff_s * (2 ** (attempt - 1)))
                continue
            raise last_error from exc

        if 200 <= status < 300:
            return AlertDelivery(status_code=status, attempts=attempt, fmt=config.fmt)

        snippet = resp_body.decode("utf-8", errors="replace")[:200]
        retryable = status in RETRYABLE_STATUS_CODES
        last_error = AlertError(
            f"Alert webhook returned HTTP {status}: {snippet}",
            status_code=status,
            retryable=retryable,
            attempts=attempt,
        )
        if retryable and attempt < max_attempts:
            sleep(config.backoff_s * (2 ** (attempt - 1)))
            continue
        raise last_error

    assert last_error is not None
    raise last_error


def build_error_alert_callback(
    config: AlertConfig,
    *,
    transport: TransportFn = _default_transport,
    sleep: Callable[[float], None] = time.sleep,
    on_failure: Callable[[Exception, RunRecord], None] | None = None,
) -> Callable[[RunRecord], None]:
    """Return an ``on_error_alert`` callback safe to pass to ``process_enquiry``.

    Alert delivery failures are caught and forwarded to ``on_failure`` (if set)
    so an alerting outage never breaks lead ingestion.
    """

    def _callback(record: RunRecord) -> None:
        try:
            send_error_alert(record, config, transport=transport, sleep=sleep)
        except Exception as exc:  # noqa: BLE001
            if on_failure is not None:
                on_failure(exc, record)

    return _callback
