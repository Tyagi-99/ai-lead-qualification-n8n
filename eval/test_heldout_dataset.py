"""Integrity tests for the 30-case held-out evaluation dataset (eval/data/heldout_cases.jsonl)."""

import json
import re
from collections import Counter
from pathlib import Path

from eval.schema import LABELS, load_dataset

DATA_DIR = Path(__file__).resolve().parent / "data"
HELDOUT = DATA_DIR / "heldout_cases.jsonl"
DEV_SET = DATA_DIR / "cases.jsonl"

_EMAIL_IN_TEXT_RE = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
_PHONE_LIKE_RE = re.compile(r"\+?\d[\d\s-]{7,}\d")


def raw_records(path: Path = HELDOUT) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def test_heldout_has_30_valid_cases():
    cases = load_dataset(HELDOUT, expected_size=30)
    assert len(cases) == 30


def test_heldout_ids_are_distinct_from_development_set():
    ids = [c.id for c in load_dataset(HELDOUT)]
    dev_ids = {c.id for c in load_dataset(DEV_SET)}
    assert ids == [f"heldout-{i:03d}" for i in range(1, 31)]
    assert not set(ids) & dev_ids


def test_heldout_is_balanced_across_labels():
    counts = Counter(c.expected_label for c in load_dataset(HELDOUT))
    assert set(counts) == set(LABELS)
    assert max(counts.values()) - min(counts.values()) <= 1
    assert min(counts.values()) >= 7


def test_heldout_has_no_overlap_with_development_set():
    heldout = load_dataset(HELDOUT)
    dev = load_dataset(DEV_SET)
    dev_messages = {_norm(c.enquiry.message) for c in dev}
    dev_emails = {c.enquiry.email for c in dev}
    heldout_messages = [_norm(c.enquiry.message) for c in heldout]
    assert len(set(heldout_messages)) == len(heldout_messages)
    assert not set(heldout_messages) & dev_messages
    assert not {c.enquiry.email for c in heldout} & dev_emails


def test_heldout_uses_only_example_email_addresses():
    for case in load_dataset(HELDOUT):
        assert case.enquiry.email.endswith("@example.com")
        # Any email address written inside the message must also be synthetic.
        for domain in _EMAIL_IN_TEXT_RE.findall(case.enquiry.message):
            assert domain.lower() == "example.com" or domain.lower().endswith(".example.com")


def test_heldout_phone_numbers_are_synthetic():
    for case in load_dataset(HELDOUT):
        for phone in _PHONE_LIKE_RE.findall(case.enquiry.message):
            digits = re.sub(r"\D", "", phone)
            # Synthetic numbers contain an obvious run of zeros.
            assert "00000" in digits, f"{case.id} contains a non-synthetic phone number"


def test_heldout_has_no_predictions_and_has_notes():
    records = raw_records()
    assert all("predicted_label" not in r for r in records)
    assert all(r.get("notes", "").strip() for r in records)


def test_heldout_covers_requested_edge_cases():
    cases = load_dataset(HELDOUT)
    countries = {c.enquiry.country for c in cases}
    assert {"UAE", "Saudi Arabia", "India"} <= countries
    messages = " ".join(c.enquiry.message.lower() for c in cases)
    assert "limited" in messages  # polite low-budget enquiry
    assert "urgently" in messages  # urgent short message
    assert any(c.expected_label == "spam" and "seo" not in c.enquiry.message.lower() for c in cases)
