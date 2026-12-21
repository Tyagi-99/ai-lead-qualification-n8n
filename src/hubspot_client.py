"""HubSpot CRM v3 client for upserting contacts and creating deals.

Uses only the Python standard library (urllib.request) with injectable
transport, sleep, and clock functions for deterministic testing. Transient
failures (HTTP 408/429/5xx and network errors) are retried with exponential
backoff and Retry-After support.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from src.scorer import ScoreResult

DEFAULT_HUBSPOT_BASE_URL = "https://api.hubapi.com"
DEFAULT_DEAL_PIPELINE = "default"
DEFAULT_DEAL_STAGE = "appointmentscheduled"
RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
DEAL_LABELS = frozenset({"hot", "warm"})

LEAD_STATUS_BY_LABEL: dict[str, str] = {
    "hot": "OPEN_DEAL",
    "warm": "IN_PROGRESS",
    "cold": "OPEN",
}

TransportFn = Callable[[urllib.request.Request, float], tuple[int, Mapping[str, str], bytes]]


class HubSpotError(RuntimeError):
    """Raised when a HubSpot CRM API request fails after retries."""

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
class HubSpotConfig:
    access_token: str
    base_url: str = DEFAULT_HUBSPOT_BASE_URL
    deal_pipeline: str = DEFAULT_DEAL_PIPELINE
    deal_stage: str = DEFAULT_DEAL_STAGE
    timeout_s: float = 15.0
    max_retries: int = 2
    backoff_s: float = 0.5

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "HubSpotConfig":
        source = os.environ if env is None else env
        token = (source.get("HUBSPOT_ACCESS_TOKEN") or "").strip()
        if not token:
            raise ValueError("HUBSPOT_ACCESS_TOKEN is required")
        base_url = (source.get("HUBSPOT_BASE_URL") or DEFAULT_HUBSPOT_BASE_URL).strip() or DEFAULT_HUBSPOT_BASE_URL
        pipeline = (source.get("HUBSPOT_DEAL_PIPELINE") or DEFAULT_DEAL_PIPELINE).strip() or DEFAULT_DEAL_PIPELINE
        stage = (source.get("HUBSPOT_DEAL_STAGE") or DEFAULT_DEAL_STAGE).strip() or DEFAULT_DEAL_STAGE
        return cls(
            access_token=token,
            base_url=base_url.rstrip("/"),
            deal_pipeline=pipeline,
            deal_stage=stage,
        )


@dataclass(frozen=True)
class ContactUpsertResult:
    contact_id: str
    action: str  # "created" | "updated"
    attempts: int


@dataclass(frozen=True)
class DealCreateResult:
    deal_id: str
    contact_id: str
    attempts: int


@dataclass(frozen=True)
class HubSpotSyncResult:
    skipped: bool
    contact_id: str | None = None
    contact_action: str | None = None
    deal_id: str | None = None
    attempts: int = 0
    latency_ms: int = 0
    reason: str | None = None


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


def _split_name(full_name: str) -> tuple[str, str]:
    parts = [p for p in full_name.strip().split() if p]
    if not parts:
        return "", ""
    if len(parts) == 1:
        return parts[0], ""
    return parts[0], " ".join(parts[1:])


def _hubspot_request(
    method: str,
    path: str,
    payload: Mapping[str, Any] | None,
    config: HubSpotConfig,
    *,
    transport: TransportFn = _default_transport,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[dict[str, Any], int]:
    url = f"{config.base_url.rstrip('/')}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Authorization": f"Bearer {config.access_token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    max_attempts = max(1, config.max_retries + 1)
    last_error: HubSpotError | None = None

    for attempt in range(1, max_attempts + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            status, resp_headers, resp_body = transport(req, config.timeout_s)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = HubSpotError(
                f"HubSpot network error on {method} {path}: {exc}",
                status_code=None,
                retryable=True,
                attempts=attempt,
            )
            if attempt < max_attempts:
                sleep(config.backoff_s * (2 ** (attempt - 1)))
                continue
            raise last_error from exc

        if 200 <= status < 300:
            if not resp_body:
                return {}, attempt
            try:
                parsed = json.loads(resp_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise HubSpotError(
                    f"HubSpot returned invalid JSON on {method} {path}: {exc}",
                    status_code=status,
                    retryable=False,
                    attempts=attempt,
                ) from exc
            if not isinstance(parsed, dict):
                raise HubSpotError(
                    f"HubSpot returned unexpected JSON payload on {method} {path}",
                    status_code=status,
                    retryable=False,
                    attempts=attempt,
                )
            return parsed, attempt

        snippet = resp_body.decode("utf-8", errors="replace")[:300].strip()
        retryable = status in RETRYABLE_STATUS_CODES
        last_error = HubSpotError(
            f"HubSpot API returned HTTP {status} on {method} {path}: {snippet or 'empty body'}",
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


def build_contact_properties(enquiry: Any, label: str) -> dict[str, str]:
    """Build HubSpot CRM contact properties from an enquiry and qualification label."""
    data = _enquiry_to_dict(enquiry)
    email = str(data.get("email") or "").strip().lower()
    if not email:
        raise ValueError("enquiry.email is required to upsert a HubSpot contact")

    firstname, lastname = _split_name(str(data.get("name") or ""))
    props: dict[str, str] = {
        "email": email,
        "hs_lead_status": LEAD_STATUS_BY_LABEL.get(label, "OPEN"),
        "lead_qualification_label": label,
    }
    if firstname:
        props["firstname"] = firstname
    if lastname:
        props["lastname"] = lastname
    for src_key, hs_key in (
        ("company", "company"),
        ("country", "country"),
        ("phone", "phone"),
        ("source", "lead_source"),
    ):
        val = data.get(src_key)
        if isinstance(val, str) and val.strip():
            props[hs_key] = val.strip()
    return props


def upsert_contact(
    enquiry: Any,
    label: str,
    config: HubSpotConfig,
    *,
    transport: TransportFn = _default_transport,
    sleep: Callable[[float], None] = time.sleep,
) -> ContactUpsertResult:
    """Find an existing contact by email and update it, or create a new contact."""
    props = build_contact_properties(enquiry, label)
    search_payload = {
        "filterGroups": [
            {
                "filters": [
                    {
                        "propertyName": "email",
                        "operator": "EQ",
                        "value": props["email"],
                    }
                ]
            }
        ],
        "properties": ["email"],
        "limit": 1,
    }
    search_data, attempts = _hubspot_request(
        "POST",
        "/crm/v3/objects/contacts/search",
        search_payload,
        config,
        transport=transport,
        sleep=sleep,
    )
    results = search_data.get("results") or []
    if isinstance(results, list) and results:
        existing_id = str(results[0].get("id") or "").strip()
        if not existing_id:
            raise HubSpotError("HubSpot search result missing contact id", attempts=attempts)
        _, patch_attempts = _hubspot_request(
            "PATCH",
            f"/crm/v3/objects/contacts/{existing_id}",
            {"properties": props},
            config,
            transport=transport,
            sleep=sleep,
        )
        return ContactUpsertResult(
            contact_id=existing_id,
            action="updated",
            attempts=attempts + patch_attempts,
        )

    created, create_attempts = _hubspot_request(
        "POST",
        "/crm/v3/objects/contacts",
        {"properties": props},
        config,
        transport=transport,
        sleep=sleep,
    )
    contact_id = str(created.get("id") or "").strip()
    if not contact_id:
        raise HubSpotError("HubSpot create contact response missing id", attempts=attempts + create_attempts)
    return ContactUpsertResult(
        contact_id=contact_id,
        action="created",
        attempts=attempts + create_attempts,
    )


def create_deal_for_contact(
    contact_id: str,
    enquiry: Any,
    label: str,
    config: HubSpotConfig,
    *,
    transport: TransportFn = _default_transport,
    sleep: Callable[[float], None] = time.sleep,
) -> DealCreateResult:
    """Create a HubSpot deal associated with the given contact."""
    data = _enquiry_to_dict(enquiry)
    company = str(data.get("company") or "").strip()
    name = str(data.get("name") or "").strip()
    subject = company or name or str(data.get("email") or "Website Enquiry")
    message = str(data.get("message") or "").strip()

    deal_payload = {
        "properties": {
            "dealname": f"[{label.upper()}] {subject} — Website Enquiry",
            "pipeline": config.deal_pipeline,
            "dealstage": config.deal_stage,
            "description": message[:1000],
        },
        "associations": [
            {
                "to": {"id": contact_id},
                "types": [
                    {
                        "associationCategory": "HUBSPOT_DEFINED",
                        "associationTypeId": 3,  # Deal to Contact
                    }
                ],
            }
        ],
    }
    created, attempts = _hubspot_request(
        "POST",
        "/crm/v3/objects/deals",
        deal_payload,
        config,
        transport=transport,
        sleep=sleep,
    )
    deal_id = str(created.get("id") or "").strip()
    if not deal_id:
        raise HubSpotError("HubSpot create deal response missing id", attempts=attempts)
    return DealCreateResult(deal_id=deal_id, contact_id=contact_id, attempts=attempts)


def sync_qualified_lead(
    enquiry: Any,
    score_result: ScoreResult,
    config: HubSpotConfig,
    *,
    transport: TransportFn = _default_transport,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> HubSpotSyncResult:
    """Sync a qualified enquiry to HubSpot CRM.

    Policy:
    - spam: skipped (never written to CRM).
    - cold: contact upserted, no deal created.
    - warm / hot: contact upserted and an associated deal created.
    """
    start = clock()
    label = score_result.label
    if label == "spam":
        return HubSpotSyncResult(
            skipped=True,
            attempts=0,
            latency_ms=0,
            reason="spam_skipped",
        )

    contact = upsert_contact(enquiry, label, config, transport=transport, sleep=sleep)
    total_attempts = contact.attempts
    deal_id: str | None = None

    if label in DEAL_LABELS:
        deal = create_deal_for_contact(
            contact.contact_id,
            enquiry,
            label,
            config,
            transport=transport,
            sleep=sleep,
        )
        deal_id = deal.deal_id
        total_attempts += deal.attempts

    latency_ms = max(0, int(round((clock() - start) * 1000)))
    return HubSpotSyncResult(
        skipped=False,
        contact_id=contact.contact_id,
        contact_action=contact.action,
        deal_id=deal_id,
        attempts=total_attempts,
        latency_ms=latency_ms,
    )
