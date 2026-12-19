"""Tests for the 50-case labelled evaluation dataset (eval/data/cases.jsonl)."""

import json
from collections import Counter
from pathlib import Path

from eval.schema import LABELS, load_dataset

DATASET = Path(__file__).resolve().parent / "data" / "cases.jsonl"


def raw_records():
    return [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_dataset_has_50_valid_cases():
    cases = load_dataset(DATASET, expected_size=50)
    assert len(cases) == 50


def test_every_label_is_represented():
    counts = Counter(c.expected_label for c in load_dataset(DATASET))
    assert set(counts) == set(LABELS)
    assert min(counts.values()) >= 10


def test_case_ids_are_sequential_and_unique():
    ids = [c.id for c in load_dataset(DATASET)]
    assert ids == [f"case-{i:03d}" for i in range(1, 51)]


def test_dataset_has_no_predictions_yet():
    # Predictions belong to an evaluation run, not to the labelled ground truth.
    assert all("predicted_label" not in r for r in raw_records())


def test_every_case_has_a_labelling_note():
    assert all(r.get("notes", "").strip() for r in raw_records())


def test_dataset_uses_only_example_email_addresses():
    # Synthetic enquiries must not contain real people's contact details.
    assert all(c.enquiry.email.endswith("@example.com") for c in load_dataset(DATASET))


def test_messages_are_distinct():
    messages = [c.enquiry.message.lower() for c in load_dataset(DATASET)]
    assert len(set(messages)) == len(messages)
