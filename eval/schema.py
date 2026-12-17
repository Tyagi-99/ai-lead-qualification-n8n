"""Validation for the lead-qualification evaluation dataset.

Each evaluation case is one test enquiry plus the manual label it should
receive. Cases are stored one JSON object per line (JSONL):

    {
      "id": "case-001",
      "enquiry": {
        "name": "...",
        "email": "...",
        "message": "...",
        "company": "...",     # optional
        "country": "...",     # optional
        "source": "website"   # optional
      },
      "expected_label": "hot",
      "predicted_label": "warm"  # optional, filled in after the AI step runs
    }

Only the Python standard library is used.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

LABELS: tuple[str, ...] = ("hot", "warm", "cold", "spam")
REQUIRED_ENQUIRY_FIELDS: tuple[str, ...] = ("name", "email", "message")
OPTIONAL_ENQUIRY_FIELDS: tuple[str, ...] = ("company", "country", "source")

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")

MAX_MESSAGE_LENGTH = 5000


class ValidationError(ValueError):
    """Raised when an evaluation case or dataset is invalid."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("; ".join(errors))


@dataclass(frozen=True)
class Enquiry:
    name: str
    email: str
    message: str
    company: str | None = None
    country: str | None = None
    source: str | None = None


@dataclass(frozen=True)
class EvalCase:
    id: str
    enquiry: Enquiry
    expected_label: str
    predicted_label: str | None = None
    notes: str | None = field(default=None, compare=False)


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_enquiry(data: Any, prefix: str = "enquiry") -> list[str]:
    """Return a list of problems with an enquiry object (empty if valid)."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return [f"{prefix} must be an object"]

    for key in REQUIRED_ENQUIRY_FIELDS:
        if key not in data:
            errors.append(f"{prefix}.{key} is required")
        elif not _is_non_empty_str(data[key]):
            errors.append(f"{prefix}.{key} must be a non-empty string")

    email = data.get("email")
    if _is_non_empty_str(email) and not _EMAIL_RE.match(email.strip()):
        errors.append(f"{prefix}.email is not a valid email address")

    message = data.get("message")
    if isinstance(message, str) and len(message) > MAX_MESSAGE_LENGTH:
        errors.append(f"{prefix}.message exceeds {MAX_MESSAGE_LENGTH} characters")

    for key in OPTIONAL_ENQUIRY_FIELDS:
        if key in data and data[key] is not None and not isinstance(data[key], str):
            errors.append(f"{prefix}.{key} must be a string when provided")

    allowed = set(REQUIRED_ENQUIRY_FIELDS) | set(OPTIONAL_ENQUIRY_FIELDS)
    for key in data:
        if key not in allowed:
            errors.append(f"{prefix}.{key} is not a recognized field")

    return errors


def validate_case(data: Any, index: int | None = None) -> list[str]:
    """Return a list of problems with one evaluation case (empty if valid)."""
    where = f"case[{index}]" if index is not None else "case"
    if not isinstance(data, dict):
        return [f"{where} must be an object"]

    errors: list[str] = []
    case_id = data.get("id")
    if not _is_non_empty_str(case_id):
        errors.append(f"{where}.id is required and must be a non-empty string")
    elif not _ID_RE.match(case_id):
        errors.append(f"{where}.id '{case_id}' may only contain letters, digits, '-' and '_'")

    if "enquiry" not in data:
        errors.append(f"{where}.enquiry is required")
    else:
        errors.extend(validate_enquiry(data["enquiry"], prefix=f"{where}.enquiry"))

    expected = data.get("expected_label")
    if expected is None:
        errors.append(f"{where}.expected_label is required")
    elif expected not in LABELS:
        errors.append(f"{where}.expected_label '{expected}' must be one of {', '.join(LABELS)}")

    predicted = data.get("predicted_label")
    if predicted is not None and predicted not in LABELS:
        errors.append(f"{where}.predicted_label '{predicted}' must be one of {', '.join(LABELS)}")

    notes = data.get("notes")
    if notes is not None and not isinstance(notes, str):
        errors.append(f"{where}.notes must be a string when provided")

    return errors


def parse_case(data: dict[str, Any]) -> EvalCase:
    errors = validate_case(data)
    if errors:
        raise ValidationError(errors)
    e = data["enquiry"]
    return EvalCase(
        id=data["id"],
        enquiry=Enquiry(
            name=e["name"].strip(),
            email=e["email"].strip().lower(),
            message=e["message"].strip(),
            company=e.get("company"),
            country=e.get("country"),
            source=e.get("source"),
        ),
        expected_label=data["expected_label"],
        predicted_label=data.get("predicted_label"),
        notes=data.get("notes"),
    )


def validate_dataset(records: Iterable[Any], expected_size: int | None = None) -> list[str]:
    """Validate all cases and check for duplicate IDs and (optionally) dataset size."""
    records = list(records)
    errors: list[str] = []
    seen: dict[str, int] = {}
    for i, record in enumerate(records):
        errors.extend(validate_case(record, index=i))
        if isinstance(record, dict) and _is_non_empty_str(record.get("id")):
            if record["id"] in seen:
                errors.append(
                    f"case[{i}].id '{record['id']}' duplicates case[{seen[record['id']]}]"
                )
            else:
                seen[record["id"]] = i
    if expected_size is not None and len(records) != expected_size:
        errors.append(f"dataset has {len(records)} cases, expected {expected_size}")
    return errors


def load_dataset(path: str | Path, expected_size: int | None = None) -> list[EvalCase]:
    """Load and validate a JSONL dataset. Raises ValidationError if anything is invalid."""
    records: list[Any] = []
    errors: list[str] = []
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                errors.append(f"line {line_no}: invalid JSON ({exc.msg})")
    errors.extend(validate_dataset(records, expected_size=expected_size))
    if errors:
        raise ValidationError(errors)
    return [parse_case(r) for r in records]


def score_predictions(cases: Iterable[EvalCase]) -> dict[str, Any]:
    """Compare predicted labels with manual labels.

    Cases without a prediction count as incorrect, so an incomplete run can
    never inflate accuracy.
    """
    cases = list(cases)
    total = len(cases)
    correct = 0
    missing = 0
    per_label = {label: {"expected": 0, "correct": 0} for label in LABELS}
    confusion = {label: {p: 0 for p in (*LABELS, "missing")} for label in LABELS}

    for case in cases:
        per_label[case.expected_label]["expected"] += 1
        predicted = case.predicted_label
        if predicted is None:
            missing += 1
            confusion[case.expected_label]["missing"] += 1
            continue
        confusion[case.expected_label][predicted] += 1
        if predicted == case.expected_label:
            correct += 1
            per_label[case.expected_label]["correct"] += 1

    return {
        "total": total,
        "correct": correct,
        "missing_predictions": missing,
        "accuracy": (correct / total) if total else None,
        "per_label": per_label,
        "confusion": confusion,
    }


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print("usage: python -m eval.schema <cases.jsonl> [expected_size]")
        return 2
    expected_size = int(argv[1]) if len(argv) > 1 else None
    try:
        cases = load_dataset(argv[0], expected_size=expected_size)
    except ValidationError as exc:
        print("Dataset is invalid:")
        for err in exc.errors:
            print(f"  - {err}")
        return 1
    print(f"Dataset is valid: {len(cases)} cases")
    if any(c.predicted_label is not None for c in cases):
        result = score_predictions(cases)
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
