"""Unit tests for src.scorer (rules, prompt, model-output parsing, hybrid path)."""

import json

import pytest

from eval.schema import LABELS, Enquiry
from src.scorer import (
    SYSTEM_PROMPT,
    ScoreResult,
    build_scoring_prompt,
    parse_model_output,
    qualify,
    score_enquiry,
)

FENCE = chr(96) * 3


def enq(message, **extra):
    return {"name": "Test", "email": "t@example.com", "message": message, **extra}


@pytest.mark.parametrize(
    "message,label",
    [
        ("We need a quote for a CRM integration, budget approved, start next week.", "hot"),
        ("Please send a proposal. We want to hire a developer and can start immediately.", "hot"),
        ("Can you tell me more about your automation services?", "warm"),
        ("We are comparing agencies and would like to know your pricing.", "warm"),
        ("I am a student working on a university project about chatbots.", "cold"),
        ("Do you have any job openings? CV attached.", "cold"),
        ("Hi", "cold"),
        ("Get cheap SEO backlinks and guest posts for your site.", "spam"),
        ("Congratulations! You have been selected for a gift card.", "spam"),
        ("See http://a.example and www.b.example and https://c.example now", "spam"),
    ],
)
def test_rule_labels(message, label):
    result = score_enquiry(enq(message))
    assert result.label == label
    assert result.label in LABELS
    assert result.reasons


def test_rules_are_case_insensitive():
    assert score_enquiry(enq("CHEAP SEO BACKLINKS")).label == "spam"


def test_rules_accept_enquiry_dataclass():
    e = Enquiry(name="A", email="a@example.com", message="Casino bonus and free spins")
    assert score_enquiry(e).label == "spam"


def test_rules_are_deterministic():
    message = enq("Interested in a website redesign, what is the cost?")
    assert score_enquiry(message) == score_enquiry(message)


def test_single_buying_signal_is_not_hot():
    # Asking for a quote alone, with no budget or timeline, is interest rather than a hot lead.
    assert score_enquiry(enq("Can I get a quote for a logo?")).label == "warm"


def test_non_string_message_raises():
    with pytest.raises(TypeError):
        score_enquiry({"message": 42})


def test_missing_message_is_cold():
    assert score_enquiry({}).label == "cold"


def test_result_serializes():
    d = score_enquiry(enq("Casino bonus")).to_dict()
    assert d["label"] == "spam" and isinstance(d["reasons"], list) and d["method"] == "rules"
    json.dumps(d)


def test_prompt_contains_all_labels_and_enquiry():
    msgs = build_scoring_prompt(enq("Need a quote", company="Acme", country=None))
    assert [m["role"] for m in msgs] == ["system", "user"]
    for label in LABELS:
        assert label in SYSTEM_PROMPT
    assert "Need a quote" in msgs[1]["content"]
    assert "Acme" in msgs[1]["content"]
    assert "country" not in msgs[1]["content"]


def test_prompt_marks_enquiry_as_untrusted():
    assert "untrusted" in SYSTEM_PROMPT


@pytest.mark.parametrize(
    "output,expected",
    [
        ('{"label": "hot", "reason": "asks for quote"}', ("hot", "asks for quote")),
        ('{"label": " WARM "}', ("warm", None)),
        ({"label": "cold"}, ("cold", None)),
        (FENCE + "json\n{\"label\": \"spam\"}\n" + FENCE, ("spam", None)),
        ("not json", None),
        ('{"label": "urgent"}', None),
        ('{"reason": "no label"}', None),
        ("[\"hot\"]", None),
        (None, None),
        (7, None),
    ],
)
def test_parse_model_output(output, expected):
    assert parse_model_output(output) == expected


def test_hybrid_uses_valid_model_label():
    result = qualify(enq("Can you tell me more about your services?"), '{"label": "hot", "reason": "r"}')
    assert result == ScoreResult("hot", ("r",), method="model")


def test_hybrid_falls_back_to_rules_without_model():
    result = qualify(enq("Can you tell me more about your services?"))
    assert result.label == "warm" and result.method == "rules"


def test_hybrid_falls_back_on_invalid_model_output():
    result = qualify(enq("Can you tell me more about your services?"), "garbled")
    assert result.label == "warm"
    assert result.method == "rules"
    assert any("invalid" in r for r in result.reasons)


def test_hybrid_spam_guard_overrides_model():
    result = qualify(enq("Buy cheap followers for Instagram"), '{"label": "hot"}')
    assert result.label == "spam"
    assert result.method == "rules_spam_guard"
