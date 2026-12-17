"""Tests for eval.schema. Run with: python -m pytest -q"""

import json

import pytest

from eval.schema import (
    EvalCase,
    ValidationError,
    load_dataset,
    parse_case,
    score_predictions,
    validate_case,
    validate_dataset,
    validate_enquiry,
)


def make_case(case_id="case-001", expected="hot", predicted=None, **enquiry_overrides):
    enquiry = {
        "name": "Test Buyer",
        "email": "buyer@example.com",
        "message": "We need a quote for 20 office chairs, delivery to Dubai next month.",
        "company": "Example Trading",
        "country": "UAE",
        "source": "website",
    }
    enquiry.update(enquiry_overrides)
    case = {"id": case_id, "enquiry": enquiry, "expected_label": expected}
    if predicted is not None:
        case["predicted_label"] = predicted
    return case


def write_jsonl(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def test_valid_case_has_no_errors():
    assert validate_case(make_case()) == []


def test_parse_case_normalizes_fields():
    case = parse_case(make_case(email="  Buyer@Example.COM ", name="  Test Buyer "))
    assert isinstance(case, EvalCase)
    assert case.enquiry.email == "buyer@example.com"
    assert case.enquiry.name == "Test Buyer"


@pytest.mark.parametrize("missing", ["name", "email", "message"])
def test_missing_required_enquiry_field(missing):
    case = make_case()
    del case["enquiry"][missing]
    errors = validate_case(case)
    assert any(f"enquiry.{missing} is required" in e for e in errors)


@pytest.mark.parametrize("email", ["not-an-email", "a@b", "a b@example.com", "@example.com"])
def test_invalid_email(email):
    errors = validate_enquiry(make_case(email=email)["enquiry"])
    assert any("not a valid email" in e for e in errors)


def test_unknown_enquiry_field_is_rejected():
    case = make_case()
    case["enquiry"]["phone"] = "000"
    assert any("not a recognized field" in e for e in validate_case(case))


def test_message_too_long():
    errors = validate_enquiry(make_case(message="x" * 5001)["enquiry"])
    assert any("exceeds" in e for e in errors)


@pytest.mark.parametrize("label", ["HOT", "urgent", "", 3])
def test_invalid_expected_label(label):
    errors = validate_case(make_case(expected=label))
    assert any("expected_label" in e for e in errors)


def test_invalid_predicted_label():
    errors = validate_case(make_case(predicted="maybe"))
    assert any("predicted_label" in e for e in errors)


def test_invalid_id():
    errors = validate_case(make_case(case_id="bad id!"))
    assert any(".id" in e for e in errors)


def test_case_must_be_object():
    assert validate_case(["not", "a", "case"]) == ["case must be an object"]


def test_duplicate_ids_are_reported():
    errors = validate_dataset([make_case("case-001"), make_case("case-001")])
    assert any("duplicates" in e for e in errors)


def test_expected_size_is_checked():
    records = [make_case(f"case-{i:03d}") for i in range(3)]
    errors = validate_dataset(records, expected_size=50)
    assert any("expected 50" in e for e in errors)
    assert validate_dataset(records, expected_size=3) == []


def test_load_dataset_roundtrip(tmp_path):
    path = write_jsonl(tmp_path / "cases.jsonl", [make_case("case-001"), make_case("case-002", "spam")])
    cases = load_dataset(path, expected_size=2)
    assert [c.id for c in cases] == ["case-001", "case-002"]
    assert cases[1].expected_label == "spam"


def test_load_dataset_reports_bad_json(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(make_case()) + "\n{broken\n", encoding="utf-8")
    with pytest.raises(ValidationError) as exc:
        load_dataset(path)
    assert any("invalid JSON" in e for e in exc.value.errors)


def test_score_predictions_counts_missing_as_incorrect():
    cases = [
        parse_case(make_case("case-001", "hot", "hot")),
        parse_case(make_case("case-002", "warm", "cold")),
        parse_case(make_case("case-003", "cold")),
        parse_case(make_case("case-004", "spam", "spam")),
    ]
    result = score_predictions(cases)
    assert result["total"] == 4
    assert result["correct"] == 2
    assert result["missing_predictions"] == 1
    assert result["accuracy"] == pytest.approx(0.5)
    assert result["per_label"]["hot"] == {"expected": 1, "correct": 1}
    assert result["confusion"]["cold"]["missing"] == 1
    assert result["confusion"]["warm"]["cold"] == 1


def test_score_predictions_empty_dataset():
    assert score_predictions([])["accuracy"] is None
