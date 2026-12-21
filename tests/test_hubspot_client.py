"""Unit tests for the HubSpot CRM v3 integration client."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

import pytest

from eval.schema import Enquiry
from src.hubspot_client import (
    HubSpotConfig,
    HubSpotError,
    build_contact_properties,
    sync_qualified_lead,
    upsert_contact,
)
from src.scorer import ScoreResult


SAMPLE_ENQUIRY = Enquiry(
    name="Sara Al Mansoori",
    email="sara@gulflogistics.example.com",
    message="We need an AI lead automation quote for our Dubai sales team. Budget AED 25,000, ready to start next week.",
    company="Gulf Logistics LLC",
    country="UAE",
    source="website",
)


def _json_response(status: int, body: dict[str, Any], headers: dict[str, str] | None = None):
    return status, headers or {}, json.dumps(body).encode("utf-8")


def test_config_from_env_requires_token() -> None:
    with pytest.raises(ValueError, match="HUBSPOT_ACCESS_TOKEN"):
        HubSpotConfig.from_env({})


def test_config_from_env_reads_values() -> None:
    cfg = HubSpotConfig.from_env(
        {
            "HUBSPOT_ACCESS_TOKEN": "pat-test-123",
            "HUBSPOT_BASE_URL": "https://api.hubapi.com/",
            "HUBSPOT_DEAL_PIPELINE": "sales",
            "HUBSPOT_DEAL_STAGE": "qualifiedtobuy",
        }
    )
    assert cfg.access_token == "pat-test-123"
    assert cfg.base_url == "https://api.hubapi.com"
    assert cfg.deal_pipeline == "sales"
    assert cfg.deal_stage == "qualifiedtobuy"


def test_build_contact_properties_splits_name_and_maps_status() -> None:
    props = build_contact_properties(SAMPLE_ENQUIRY, "hot")
    assert props["email"] == "sara@gulflogistics.example.com"
    assert props["firstname"] == "Sara"
    assert props["lastname"] == "Al Mansoori"
    assert props["company"] == "Gulf Logistics LLC"
    assert props["country"] == "UAE"
    assert props["lead_source"] == "website"
    assert props["hs_lead_status"] == "OPEN_DEAL"
    assert props["lead_qualification_label"] == "hot"


def test_sync_skips_spam_without_network_calls() -> None:
    called = False

    def transport(req: urllib.request.Request, timeout_s: float):
        nonlocal called
        called = True
        return _json_response(200, {})

    cfg = HubSpotConfig(access_token="pat-test")
    result = sync_qualified_lead(
        SAMPLE_ENQUIRY,
        ScoreResult(label="spam", reasons=("SEO pitch",), method="rules"),
        cfg,
        transport=transport,
    )
    assert result.skipped is True
    assert result.reason == "spam_skipped"
    assert result.contact_id is None
    assert result.deal_id is None
    assert called is False


def test_sync_hot_lead_creates_contact_and_associated_deal() -> None:
    requests_seen: list[tuple[str, str, dict[str, Any]]] = []
    responses = [
        _json_response(200, {"results": []}),  # search: not found
        _json_response(201, {"id": "cnt-101"}),  # create contact
        _json_response(201, {"id": "deal-202"}),  # create deal
    ]

    def transport(req: urllib.request.Request, timeout_s: float):
        body = json.loads(req.data.decode("utf-8")) if req.data else {}
        requests_seen.append((req.get_method(), req.full_url, body))
        return responses.pop(0)

    cfg = HubSpotConfig(access_token="pat-test")
    result = sync_qualified_lead(
        SAMPLE_ENQUIRY,
        ScoreResult(label="hot", reasons=("asks for a quote",), method="openai"),
        cfg,
        transport=transport,
    )

    assert result.skipped is False
    assert result.contact_id == "cnt-101"
    assert result.contact_action == "created"
    assert result.deal_id == "deal-202"
    assert result.attempts == 3
    assert [m for m, _, _ in requests_seen] == ["POST", "POST", "POST"]
    assert requests_seen[2][2]["associations"][0]["to"]["id"] == "cnt-101"
    assert "[HOT]" in requests_seen[2][2]["properties"]["dealname"]


def test_sync_cold_lead_updates_existing_contact_without_deal() -> None:
    requests_seen: list[tuple[str, str]] = []
    responses = [
        _json_response(200, {"results": [{"id": "cnt-55"}]}),  # search: found
        _json_response(200, {"id": "cnt-55"}),  # patch contact
    ]

    def transport(req: urllib.request.Request, timeout_s: float):
        requests_seen.append((req.get_method(), req.full_url))
        return responses.pop(0)

    cfg = HubSpotConfig(access_token="pat-test")
    result = sync_qualified_lead(
        SAMPLE_ENQUIRY,
        ScoreResult(label="cold", reasons=("just browsing",), method="rules"),
        cfg,
        transport=transport,
    )

    assert result.skipped is False
    assert result.contact_id == "cnt-55"
    assert result.contact_action == "updated"
    assert result.deal_id is None
    assert len(requests_seen) == 2
    assert requests_seen[1][0] == "PATCH"
    assert requests_seen[1][1].endswith("/crm/v3/objects/contacts/cnt-55")


def test_upsert_retries_on_429_with_retry_after() -> None:
    sleeps: list[float] = []
    responses = [
        _json_response(429, {"message": "rate limited"}, headers={"Retry-After": "1.5"}),
        _json_response(200, {"results": []}),
        _json_response(201, {"id": "cnt-999"}),
    ]

    def transport(req: urllib.request.Request, timeout_s: float):
        return responses.pop(0)

    cfg = HubSpotConfig(access_token="pat-test", max_retries=2, backoff_s=0.2)
    res = upsert_contact(
        SAMPLE_ENQUIRY,
        "warm",
        cfg,
        transport=transport,
        sleep=sleeps.append,
    )

    assert res.contact_id == "cnt-999"
    assert res.attempts == 3
    assert sleeps == [1.5]


def test_non_retryable_401_fails_immediately() -> None:
    sleeps: list[float] = []

    def transport(req: urllib.request.Request, timeout_s: float):
        return _json_response(401, {"message": "Invalid access token"})

    cfg = HubSpotConfig(access_token="pat-bad", max_retries=2)
    with pytest.raises(HubSpotError) as exc_info:
        upsert_contact(SAMPLE_ENQUIRY, "hot", cfg, transport=transport, sleep=sleeps.append)

    assert exc_info.value.status_code == 401
    assert exc_info.value.retryable is False
    assert exc_info.value.attempts == 1
    assert sleeps == []


def test_network_error_exhausts_retries() -> None:
    sleeps: list[float] = []

    def transport(req: urllib.request.Request, timeout_s: float):
        raise urllib.error.URLError("connection reset")

    cfg = HubSpotConfig(access_token="pat-test", max_retries=2, backoff_s=0.1)
    with pytest.raises(HubSpotError) as exc_info:
        upsert_contact(SAMPLE_ENQUIRY, "hot", cfg, transport=transport, sleep=sleeps.append)

    assert exc_info.value.retryable is True
    assert exc_info.value.attempts == 3
    assert sleeps == [0.1, 0.2]
