"""Unit tests for the OpenAI lead-scoring client and fallback wrapper."""

from __future__ import annotations

import json
import urllib.error

import pytest

from src.openai_client import (
    DEFAULT_MODEL,
    OpenAIConfig,
    OpenAIScoringError,
    qualify_with_openai,
    request_completion,
)

SAMPLE_HOT = {
    "name": "Nadia Al-Mansoor",
    "email": "nadia@example.com",
    "company": "Gulf Logistics LLC",
    "country": "UAE",
    "source": "website",
    "message": "We have an approved budget of AED 25,000 and need a quote for HubSpot automation starting next week.",
}

SAMPLE_SPAM = {
    "name": "SEO Pro",
    "email": "promo@example.com",
    "message": "Buy cheap backlinks and guest posts for instant #1 Google ranking!",
}


def _ok_body(content: str, model: str = "gpt-4o-mini") -> bytes:
    return json.dumps(
        {
            "model": model,
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 25, "total_tokens": 145},
        }
    ).encode("utf-8")


def test_config_from_env_requires_api_key():
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAIConfig.from_env({})


def test_config_from_env_defaults_and_overrides():
    cfg = OpenAIConfig.from_env({"OPENAI_API_KEY": "sk-test"})
    assert cfg.api_key == "sk-test"
    assert cfg.model == DEFAULT_MODEL

    custom = OpenAIConfig.from_env(
        {
            "OPENAI_API_KEY": "sk-custom",
            "OPENAI_MODEL": "gpt-4.1-mini",
            "OPENAI_BASE_URL": "https://proxy.example.com/v1/",
        }
    )
    assert custom.model == "gpt-4.1-mini"
    assert custom.base_url == "https://proxy.example.com/v1"


def test_request_completion_success_sends_expected_payload():
    seen = {}

    def fake_transport(req, timeout_s):
        seen["url"] = req.full_url
        seen["auth"] = req.get_header("Authorization")
        seen["timeout_s"] = timeout_s
        seen["body"] = json.loads(req.data.decode("utf-8"))
        return 200, {}, _ok_body('{"label": "hot", "reason": "Approved budget and urgent timeline."}')

    cfg = OpenAIConfig(api_key="sk-test", model="gpt-4o-mini", timeout_s=15.0)
    res = request_completion(SAMPLE_HOT, cfg, transport=fake_transport, sleep=lambda _: None)

    assert seen["url"] == "https://api.openai.com/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-test"
    assert seen["timeout_s"] == 15.0
    assert seen["body"]["response_format"] == {"type": "json_object"}
    assert seen["body"]["temperature"] == 0.0
    assert len(seen["body"]["messages"]) == 2
    assert res.attempts == 1
    assert res.usage["total_tokens"] == 145


def test_request_completion_retries_429_and_honors_retry_after():
    calls = {"n": 0}
    sleeps: list[float] = []

    def fake_transport(req, timeout_s):
        calls["n"] += 1
        if calls["n"] == 1:
            return 429, {"retry-after": "1.5"}, b'{"error": "rate_limit"}'
        return 200, {}, _ok_body('{"label": "hot", "reason": "Clear buying intent."}')

    cfg = OpenAIConfig(api_key="sk-test", max_retries=2, backoff_s=0.25)
    res = request_completion(SAMPLE_HOT, cfg, transport=fake_transport, sleep=sleeps.append)

    assert calls["n"] == 2
    assert sleeps == [1.5]
    assert res.attempts == 2


def test_request_completion_retries_network_error_with_exponential_backoff():
    calls = {"n": 0}
    sleeps: list[float] = []

    def fake_transport(req, timeout_s):
        calls["n"] += 1
        if calls["n"] < 3:
            raise urllib.error.URLError("temporary dns error")
        return 200, {}, _ok_body('{"label": "warm", "reason": "Exploring options."}')

    cfg = OpenAIConfig(api_key="sk-test", max_retries=2, backoff_s=0.5)
    res = request_completion(SAMPLE_HOT, cfg, transport=fake_transport, sleep=sleeps.append)

    assert calls["n"] == 3
    assert sleeps == [0.5, 1.0]
    assert res.attempts == 3


def test_request_completion_does_not_retry_401():
    calls = {"n": 0}

    def fake_transport(req, timeout_s):
        calls["n"] += 1
        return 401, {}, b'{"error": "invalid_api_key"}'

    cfg = OpenAIConfig(api_key="sk-bad", max_retries=3)
    with pytest.raises(OpenAIScoringError) as exc_info:
        request_completion(SAMPLE_HOT, cfg, transport=fake_transport, sleep=lambda _: None)

    assert calls["n"] == 1
    assert exc_info.value.status_code == 401
    assert exc_info.value.retryable is False


def test_qualify_with_openai_uses_model_label_when_valid():
    def fake_transport(req, timeout_s):
        return 200, {}, _ok_body('{"label": "hot", "reason": "Budget approved for next week."}')

    cfg = OpenAIConfig(api_key="sk-test")
    run = qualify_with_openai(SAMPLE_HOT, cfg, transport=fake_transport, sleep=lambda _: None)

    assert run.result.label == "hot"
    assert run.result.method == "model"
    assert run.fallback_error is None
    assert run.attempts == 1


def test_qualify_with_openai_spam_guard_overrides_model():
    def fake_transport(req, timeout_s):
        return 200, {}, _ok_body('{"label": "hot", "reason": "False positive"}')

    cfg = OpenAIConfig(api_key="sk-test")
    run = qualify_with_openai(SAMPLE_SPAM, cfg, transport=fake_transport, sleep=lambda _: None)

    assert run.result.label == "spam"
    assert run.result.method == "rules_spam_guard"


def test_qualify_with_openai_falls_back_to_rules_on_api_failure():
    def fake_transport(req, timeout_s):
        return 503, {}, b"upstream unavailable"

    cfg = OpenAIConfig(api_key="sk-test", max_retries=1, backoff_s=0.0)
    run = qualify_with_openai(SAMPLE_HOT, cfg, transport=fake_transport, sleep=lambda _: None)

    assert run.result.label == "hot"
    assert run.result.method == "rules"
    assert run.attempts == 2
    assert run.fallback_error is not None
    assert "503" in run.fallback_error
