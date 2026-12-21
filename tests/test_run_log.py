"""Unit tests for the JSONL run logger and end-to-end pipeline orchestrator."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from eval.schema import Enquiry
from src.hubspot_client import HubSpotConfig, HubSpotError, HubSpotSyncResult
from src.openai_client import OpenAIConfig, QualificationRun
from src.run_log import JsonlRunLogger, RunRecord, hash_email, mask_email, process_enquiry
from src.scorer import PROMPT_VERSION, ScoreResult
from src.whatsapp_client import MessageDelivery, WhatsAppConfig, WhatsAppDispatchResult, WhatsAppError


HOT_ENQUIRY = Enquiry(
    name="Layla Al Harbi",
    email="layla@riyadhbuild.example.com",
    message="We need a proposal for CRM + WhatsApp automation. Budget SAR 40,000, ready to start this month.",
    company="Riyadh Build Co",
    country="Saudi Arabia",
    source="website",
)


def test_email_privacy_helpers() -> None:
    assert len(hash_email("Layla@Example.com")) == 16
    assert hash_email("Layla@Example.com") == hash_email(" layla@example.com ")
    assert mask_email("layla@riyadhbuild.example.com") == "l***@riyadhbuild.example.com"
    assert mask_email("invalid") == "***"


def test_process_enquiry_happy_path_writes_jsonl_and_summarizes(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "runs.jsonl"
    logger = JsonlRunLogger(log_path)
    alerts: list[RunRecord] = []

    def fake_score(enquiry, cfg):
        return QualificationRun(
            result=ScoreResult(label="hot", reasons=("asks for a proposal",), method="openai"),
            prompt_version=PROMPT_VERSION,
            model=cfg.model,
            attempts=1,
            latency_ms=120,
            usage={"total_tokens": 90},
        )

    def fake_hubspot(enquiry, score_res, cfg):
        return HubSpotSyncResult(
            skipped=False,
            contact_id="cnt-7",
            contact_action="created",
            deal_id="deal-9",
            attempts=3,
            latency_ms=80,
        )

    def fake_whatsapp(enquiry, score_res, cfg, **kwargs):
        assert kwargs["hubspot_contact_id"] == "cnt-7"
        assert kwargs["hubspot_deal_id"] == "deal-9"
        return WhatsAppDispatchResult(
            skipped=False,
            alert=MessageDelivery(to=cfg.alert_recipient, message_id="wamid.1", attempts=1),
            followup=None,
            latency_ms=50,
        )

    record = process_enquiry(
        HOT_ENQUIRY,
        openai_config=OpenAIConfig(api_key="sk-test"),
        hubspot_config=HubSpotConfig(access_token="pat-test"),
        whatsapp_config=WhatsAppConfig(access_token="wa-tok", phone_number_id="1", alert_recipient="971500001111"),
        run_logger=logger,
        on_error_alert=alerts.append,
        score_fn=fake_score,
        hubspot_fn=fake_hubspot,
        whatsapp_fn=fake_whatsapp,
        now_fn=lambda: datetime(2026, 12, 21, 6, 0, tzinfo=timezone.utc),
        run_id_fn=lambda: "run-001",
    )

    assert record.status == "ok"
    assert record.run_id == "run-001"
    assert record.hubspot_status == "synced"
    assert record.hubspot_contact_id == "cnt-7"
    assert record.hubspot_deal_id == "deal-9"
    assert record.whatsapp_alert_status == "sent"
    assert record.whatsapp_followup_status == "disabled"
    assert record.errors == ()
    assert alerts == []

    # Raw email and tokens must not appear in the JSONL file
    raw_text = log_path.read_text(encoding="utf-8")
    assert "layla@riyadhbuild.example.com" not in raw_text
    assert "sk-test" not in raw_text
    assert "pat-test" not in raw_text
    assert "wa-tok" not in raw_text

    summary = logger.summarize()
    assert summary == {
        "total_runs": 1,
        "by_label": {"hot": 1},
        "by_status": {"ok": 1},
        "fallbacks": 0,
    }


def test_process_enquiry_handles_hubspot_and_whatsapp_errors_gracefully(tmp_path: Path) -> None:
    logger = JsonlRunLogger(tmp_path / "runs.jsonl")
    alerts: list[RunRecord] = []

    def failing_hubspot(enquiry, score_res, cfg):
        raise HubSpotError("HubSpot 503", status_code=503, retryable=True, attempts=3)

    def failing_whatsapp(enquiry, score_res, cfg, **kwargs):
        raise WhatsAppError("WhatsApp 500", status_code=500, retryable=True, attempts=3)

    record = process_enquiry(
        HOT_ENQUIRY,
        openai_config=None,  # rule-based scoring
        hubspot_config=HubSpotConfig(access_token="pat-test"),
        whatsapp_config=WhatsAppConfig(access_token="wa-tok", phone_number_id="1", alert_recipient="971500001111"),
        send_followup=True,
        run_logger=logger,
        on_error_alert=alerts.append,
        hubspot_fn=failing_hubspot,
        whatsapp_fn=failing_whatsapp,
    )

    assert record.status == "partial"
    assert record.label == "hot"
    assert record.hubspot_status == "error"
    assert record.whatsapp_alert_status == "error"
    assert record.whatsapp_followup_status == "error"
    assert len(record.errors) == 2
    assert len(alerts) == 1
    assert alerts[0].run_id == record.run_id
    assert logger.summarize()["by_status"] == {"partial": 1}
