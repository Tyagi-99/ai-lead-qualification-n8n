"""Tests for the error alert dispatcher (src/alerts.py)."""

from __future__ import annotations

import hashlib
import hmac
import json
import urllib.error
import urllib.request

import pytest

from src.alerts import (
    AlertConfig,
    AlertError,
    build_error_alert_callback,
    format_error_alert,
    send_error_alert,
)
from src.run_log import RunRecord, hash_email, mask_email


def _sample_record(errors: tuple[str, ...] = ("hubspot: HTTP 503",)) -> RunRecord:
    raw_email = "nadia.ali@example.com"
    return RunRecord(
        run_id="run-abc123",
        timestamp_utc="2026-12-25T05:30:00+00:00",
        status="partial",
        source="website",
        email_hash=hash_email(raw_email),
        masked_email=mask_email(raw_email),
        label="hot",
        scoring_method="openai",
        scoring_model="gpt-4o-mini",
        prompt_version="v1",
        scoring_attempts=1,
        scoring_latency_ms=420,
        fallback_used=False,
        hubspot_status="error",
        hubspot_contact_id=None,
        hubspot_deal_id=None,
        whatsapp_alert_status="sent",
        whatsapp_followup_status="disabled",
        errors=errors,
    )


def test_format_json_alert_contains_fields_and_no_raw_email() -> None:
    rec = _sample_record(("hubspot: timeout", "whatsapp: rate limited"))
    payload = format_error_alert(rec, fmt="json")
    assert payload["event"] == "lead_qualification.run_error"
    assert payload["run_id"] == "run-abc123"
    assert payload["status"] == "partial"
    assert payload["masked_email"] == "n***@example.com"
    assert payload["errors"] == ["hubspot: timeout", "whatsapp: rate limited"]
    assert "nadia.ali@example.com" not in json.dumps(payload)


def test_format_slack_alert_has_blocks() -> None:
    rec = _sample_record()
    payload = format_error_alert(rec, fmt="slack")
    assert "run-abc123" in payload["text"]
    assert len(payload["blocks"]) == 3
    assert payload["blocks"][0]["type"] == "header"
    assert "nadia.ali@example.com" not in json.dumps(payload)


def test_format_discord_alert_has_embed() -> None:
    rec = _sample_record()
    payload = format_error_alert(rec, fmt="discord")
    assert "run-abc123" in payload["content"]
    assert len(payload["embeds"]) == 1
    assert payload["embeds"][0]["timestamp"] == rec.timestamp_utc
    assert "nadia.ali@example.com" not in json.dumps(payload)


def test_alert_config_validation_and_from_env() -> None:
    assert AlertConfig.from_env({}) is None
    cfg = AlertConfig.from_env({
        "ALERT_WEBHOOK_URL": "https://hooks.example.com/alerts",
        "ALERT_WEBHOOK_FORMAT": "SLACK",
        "ALERT_WEBHOOK_SECRET": "topsecret",
        "ALERT_TIMEOUT_S": "5",
        "ALERT_MAX_RETRIES": "3",
    })
    assert cfg is not None
    assert cfg.fmt == "slack"
    assert cfg.secret == "topsecret"
    assert cfg.timeout_s == 5.0
    assert cfg.max_retries == 3

    with pytest.raises(ValueError):
        AlertConfig(webhook_url="ftp://invalid.example.com")
    with pytest.raises(ValueError):
        AlertConfig(webhook_url="https://hooks.example.com/a", fmt="teams")


def test_send_error_alert_signs_payload_and_succeeds() -> None:
    captured: list[urllib.request.Request] = []

    def transport(req: urllib.request.Request, timeout: float):
        captured.append(req)
        return 200, {}, b"ok"

    cfg = AlertConfig(webhook_url="https://hooks.example.com/alert", fmt="json", secret="s3cr3t")
    delivery = send_error_alert(_sample_record(), cfg, transport=transport, sleep=lambda _: None)

    assert delivery.status_code == 200
    assert delivery.attempts == 1
    assert len(captured) == 1
    body = captured[0].data or b""
    expected_sig = "sha256=" + hmac.new(b"s3cr3t", body, hashlib.sha256).hexdigest()
    assert captured[0].get_header("X-alert-signature") == expected_sig


def test_send_error_alert_retries_on_503_and_network_error() -> None:
    sleeps: list[float] = []
    calls = {"n": 0}

    def transport(req: urllib.request.Request, timeout: float):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.URLError("temporary dns failure")
        if calls["n"] == 2:
            return 503, {}, b"service unavailable"
        return 204, {}, b""

    cfg = AlertConfig(
        webhook_url="https://hooks.example.com/alert",
        max_retries=2,
        backoff_s=0.25,
    )
    delivery = send_error_alert(_sample_record(), cfg, transport=transport, sleep=sleeps.append)
    assert delivery.status_code == 204
    assert delivery.attempts == 3
    assert sleeps == [0.25, 0.5]


def test_send_error_alert_does_not_retry_400() -> None:
    calls = {"n": 0}

    def transport(req: urllib.request.Request, timeout: float):
        calls["n"] += 1
        return 400, {}, b"bad payload"

    cfg = AlertConfig(webhook_url="https://hooks.example.com/alert", max_retries=3)
    with pytest.raises(AlertError) as exc_info:
        send_error_alert(_sample_record(), cfg, transport=transport, sleep=lambda _: None)

    assert calls["n"] == 1
    assert exc_info.value.status_code == 400
    assert exc_info.value.retryable is False


def test_build_error_alert_callback_swallows_failure_into_sink() -> None:
    failures: list[tuple[Exception, str]] = []

    def failing_transport(req: urllib.request.Request, timeout: float):
        return 500, {}, b"boom"

    cfg = AlertConfig(webhook_url="https://hooks.example.com/alert", max_retries=0)
    cb = build_error_alert_callback(
        cfg,
        transport=failing_transport,
        sleep=lambda _: None,
        on_failure=lambda exc, rec: failures.append((exc, rec.run_id)),
    )
    # Should not raise
    cb(_sample_record())
    assert len(failures) == 1
    assert isinstance(failures[0][0], AlertError)
    assert failures[0][1] == "run-abc123"
