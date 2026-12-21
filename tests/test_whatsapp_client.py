"""Unit tests for the WhatsApp Business Cloud API client."""

from __future__ import annotations

import json
import urllib.request
from typing import Any

import pytest

from src.scorer import ScoreResult
from src.whatsapp_client import (
    WhatsAppConfig,
    WhatsAppError,
    build_sales_alert_text,
    normalize_phone,
    notify_lead,
    send_text_message,
)


def _wa_response(status: int, body: dict[str, Any], headers: dict[str, str] | None = None):
    return status, headers or {}, json.dumps(body).encode("utf-8")


def test_normalize_phone_strips_formatting_and_prefix() -> None:
    assert normalize_phone("+971 50 123 4567") == "971501234567"
    assert normalize_phone("00971-50-123-4567") == "971501234567"
    with pytest.raises(ValueError):
        normalize_phone("12345")


def test_config_from_env_validates_required_vars() -> None:
    with pytest.raises(ValueError, match="WHATSAPP_ACCESS_TOKEN"):
        WhatsAppConfig.from_env({})

    cfg = WhatsAppConfig.from_env(
        {
            "WHATSAPP_ACCESS_TOKEN": "wa-token",
            "WHATSAPP_PHONE_NUMBER_ID": "123456789",
            "WHATSAPP_ALERT_RECIPIENT": "+971 50 000 1111",
        }
    )
    assert cfg.phone_number_id == "123456789"
    assert cfg.alert_recipient == "971500001111"


def test_build_sales_alert_text_includes_crm_ids_and_signals() -> None:
    text = build_sales_alert_text(
        {
            "name": "Tariq Hassan",
            "email": "tariq@oasis.example.com",
            "company": "Oasis Trading",
            "message": "Need a HubSpot + WhatsApp integration quote ASAP.",
        },
        ScoreResult(label="hot", reasons=("asks for a quote", "urgent timeline"), method="openai"),
        hubspot_contact_id="cnt-1",
        hubspot_deal_id="deal-2",
    )
    assert "[HOT LEAD] Tariq Hassan (Oasis Trading)" in text
    assert "HubSpot Contact: cnt-1" in text
    assert "HubSpot Deal: deal-2" in text
    assert "asks for a quote" in text


def test_notify_lead_skips_cold_and_spam() -> None:
    called = False

    def transport(req: urllib.request.Request, timeout_s: float):
        nonlocal called
        called = True
        return _wa_response(200, {"messages": [{"id": "wamid.1"}]})

    cfg = WhatsAppConfig(access_token="tok", phone_number_id="100", alert_recipient="971500001111")
    for label in ("cold", "spam"):
        res = notify_lead(
            {"name": "Test", "email": "t@example.com", "message": "hello"},
            ScoreResult(label=label, reasons=(), method="rules"),
            cfg,
            transport=transport,
        )
        assert res.skipped is True
        assert res.alert is None
    assert called is False


def test_notify_lead_sends_alert_and_followup_when_enabled() -> None:
    sent_payloads: list[dict[str, Any]] = []
    responses = [
        _wa_response(200, {"messages": [{"id": "wamid.alert"}]}),
        _wa_response(200, {"messages": [{"id": "wamid.followup"}]}),
    ]

    def transport(req: urllib.request.Request, timeout_s: float):
        sent_payloads.append(json.loads(req.data.decode("utf-8")))
        return responses.pop(0)

    cfg = WhatsAppConfig(access_token="tok", phone_number_id="100", alert_recipient="971500001111")
    res = notify_lead(
        {
            "name": "Nadia Karim",
            "email": "nadia@example.com",
            "phone": "+971 55 999 8888",
            "message": "Looking for a quote for n8n CRM automation.",
        },
        ScoreResult(label="warm", reasons=("asks for a quote",), method="openai"),
        cfg,
        send_followup=True,
        transport=transport,
    )

    assert res.skipped is False
    assert res.alert is not None and res.alert.message_id == "wamid.alert"
    assert res.followup is not None and res.followup.message_id == "wamid.followup"
    assert res.followup.to == "971559998888"
    assert sent_payloads[0]["to"] == "971500001111"
    assert sent_payloads[1]["to"] == "971559998888"


def test_notify_lead_skips_followup_gracefully_when_phone_missing() -> None:
    def transport(req: urllib.request.Request, timeout_s: float):
        return _wa_response(200, {"messages": [{"id": "wamid.alert"}]})

    cfg = WhatsAppConfig(access_token="tok", phone_number_id="100", alert_recipient="971500001111")
    res = notify_lead(
        {"name": "Nadia", "email": "nadia@example.com", "message": "Need a quote ASAP."},
        ScoreResult(label="hot", reasons=("urgent timeline",), method="rules"),
        cfg,
        send_followup=True,
        transport=transport,
    )
    assert res.alert is not None
    assert res.followup is None
    assert res.followup_skipped_reason == "no_phone"


def test_send_text_message_retries_503_and_succeeds() -> None:
    sleeps: list[float] = []
    responses = [
        _wa_response(503, {"error": {"message": "temporarily unavailable"}}),
        _wa_response(200, {"messages": [{"id": "wamid.retry-ok"}]}),
    ]

    def transport(req: urllib.request.Request, timeout_s: float):
        return responses.pop(0)

    cfg = WhatsAppConfig(
        access_token="tok",
        phone_number_id="100",
        alert_recipient="971500001111",
        max_retries=2,
        backoff_s=0.25,
    )
    delivery = send_text_message("971500001111", "Hello", cfg, transport=transport, sleep=sleeps.append)
    assert delivery.message_id == "wamid.retry-ok"
    assert delivery.attempts == 2
    assert sleeps == [0.25]


def test_send_text_message_raises_on_400_without_retry() -> None:
    sleeps: list[float] = []

    def transport(req: urllib.request.Request, timeout_s: float):
        return _wa_response(400, {"error": {"message": "Invalid parameter"}})

    cfg = WhatsAppConfig(access_token="tok", phone_number_id="100", alert_recipient="971500001111")
    with pytest.raises(WhatsAppError) as exc_info:
        send_text_message("971500001111", "Hello", cfg, transport=transport, sleep=sleeps.append)

    assert exc_info.value.status_code == 400
    assert exc_info.value.retryable is False
    assert sleeps == []
