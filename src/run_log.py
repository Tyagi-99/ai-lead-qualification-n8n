"""Structured JSONL run logger and end-to-end lead-qualification pipeline.

Records every enquiry run (scoring outcome, fallback status, HubSpot sync,
WhatsApp dispatch, and any errors) as one JSON object per line, without storing
raw API tokens or full email addresses in the log.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from src.hubspot_client import HubSpotConfig, HubSpotError, HubSpotSyncResult, sync_qualified_lead
from src.openai_client import OpenAIConfig, QualificationRun, qualify_with_openai
from src.scorer import PROMPT_VERSION, qualify
from src.whatsapp_client import WhatsAppConfig, WhatsAppDispatchResult, WhatsAppError, notify_lead


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    timestamp_utc: str
    status: str  # "ok" | "partial" | "error"
    source: str | None
    email_hash: str
    masked_email: str
    label: str
    scoring_method: str
    scoring_model: str | None
    prompt_version: str
    scoring_attempts: int
    scoring_latency_ms: int
    fallback_used: bool
    hubspot_status: str  # "synced" | "skipped" | "disabled" | "error"
    hubspot_contact_id: str | None
    hubspot_deal_id: str | None
    whatsapp_alert_status: str  # "sent" | "skipped" | "disabled" | "error"
    whatsapp_followup_status: str  # "sent" | "skipped" | "disabled" | "error"
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["errors"] = list(self.errors)
        return payload


def hash_email(email: str) -> str:
    normalized = email.strip().lower().encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()[:16]


def mask_email(email: str) -> str:
    cleaned = email.strip()
    if "@" not in cleaned:
        return "***"
    local, domain = cleaned.split("@", 1)
    prefix = local[0] if local else "*"
    return f"{prefix}***@{domain}"


class JsonlRunLogger:
    """Append-only JSONL logger for lead-qualification pipeline runs."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, record: RunRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    rows.append(json.loads(stripped))
        return rows

    def summarize(self) -> dict[str, Any]:
        rows = self.read_all()
        by_label: dict[str, int] = {}
        by_status: dict[str, int] = {}
        fallbacks = 0
        for row in rows:
            lbl = str(row.get("label") or "unknown")
            st = str(row.get("status") or "unknown")
            by_label[lbl] = by_label.get(lbl, 0) + 1
            by_status[st] = by_status.get(st, 0) + 1
            if row.get("fallback_used"):
                fallbacks += 1
        return {
            "total_runs": len(rows),
            "by_label": by_label,
            "by_status": by_status,
            "fallbacks": fallbacks,
        }


def _enquiry_field(enquiry: Any, name: str) -> str | None:
    if isinstance(enquiry, Mapping):
        val = enquiry.get(name)
    else:
        val = getattr(enquiry, name, None)
    return str(val).strip() if isinstance(val, str) and val.strip() else None


def process_enquiry(
    enquiry: Any,
    *,
    openai_config: OpenAIConfig | None = None,
    hubspot_config: HubSpotConfig | None = None,
    whatsapp_config: WhatsAppConfig | None = None,
    send_followup: bool = False,
    run_logger: JsonlRunLogger | None = None,
    on_error_alert: Callable[[RunRecord], None] | None = None,
    score_fn: Callable[[Any, OpenAIConfig], QualificationRun] = qualify_with_openai,
    hubspot_fn: Callable[[Any, Any, HubSpotConfig], HubSpotSyncResult] = sync_qualified_lead,
    whatsapp_fn: Callable[..., WhatsAppDispatchResult] = notify_lead,
    now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    run_id_fn: Callable[[], str] = lambda: uuid.uuid4().hex[:12],
) -> RunRecord:
    """Run scoring -> HubSpot sync -> WhatsApp alert -> JSONL run log.

    Downstream HubSpot or WhatsApp failures are caught and recorded so the run
    is logged with status 'partial' and on_error_alert is invoked.
    """
    errors: list[str] = []

    if openai_config is not None:
        q_run = score_fn(enquiry, openai_config)
        if q_run.fallback_error:
            errors.append(f"openai: {q_run.fallback_error}")
    else:
        scored = qualify(enquiry, model_output=None)
        q_run = QualificationRun(
            result=scored,
            prompt_version=PROMPT_VERSION,
            model=None,
            attempts=0,
            latency_ms=0,
            usage={},
            fallback_error=None,
        )

    hs_status = "disabled"
    hs_contact_id: str | None = None
    hs_deal_id: str | None = None
    if hubspot_config is not None:
        try:
            hs_res = hubspot_fn(enquiry, q_run.result, hubspot_config)
            hs_status = "skipped" if hs_res.skipped else "synced"
            hs_contact_id = hs_res.contact_id
            hs_deal_id = hs_res.deal_id
        except (HubSpotError, ValueError) as exc:
            hs_status = "error"
            errors.append(f"hubspot: {exc}")

    wa_alert_status = "disabled"
    wa_followup_status = "disabled"
    if whatsapp_config is not None:
        try:
            wa_res = whatsapp_fn(
                enquiry,
                q_run.result,
                whatsapp_config,
                hubspot_contact_id=hs_contact_id,
                hubspot_deal_id=hs_deal_id,
                send_followup=send_followup,
            )
            if wa_res.skipped:
                wa_alert_status = "skipped"
                wa_followup_status = "skipped"
            else:
                wa_alert_status = "sent" if wa_res.alert is not None else "skipped"
                if send_followup:
                    wa_followup_status = "sent" if wa_res.followup is not None else "skipped"
                else:
                    wa_followup_status = "disabled"
        except (WhatsAppError, ValueError) as exc:
            wa_alert_status = "error"
            wa_followup_status = "error" if send_followup else "disabled"
            errors.append(f"whatsapp: {exc}")

    status = "partial" if errors else "ok"
    email = _enquiry_field(enquiry, "email") or ""
    record = RunRecord(
        run_id=run_id_fn(),
        timestamp_utc=now_fn().astimezone(timezone.utc).isoformat(),
        status=status,
        source=_enquiry_field(enquiry, "source"),
        email_hash=hash_email(email),
        masked_email=mask_email(email),
        label=q_run.result.label,
        scoring_method=q_run.result.method,
        scoring_model=q_run.model,
        prompt_version=q_run.prompt_version,
        scoring_attempts=q_run.attempts,
        scoring_latency_ms=q_run.latency_ms,
        fallback_used=q_run.fallback_error is not None,
        hubspot_status=hs_status,
        hubspot_contact_id=hs_contact_id,
        hubspot_deal_id=hs_deal_id,
        whatsapp_alert_status=wa_alert_status,
        whatsapp_followup_status=wa_followup_status,
        errors=tuple(errors),
    )

    if run_logger is not None:
        run_logger.append(record)
    if errors and on_error_alert is not None:
        on_error_alert(record)

    return record
