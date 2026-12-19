"""Run the deterministic baseline scorer over the labelled evaluation dataset.

Usage:
    python -m eval.run_baseline [cases.jsonl]

Prints accuracy, a per-label breakdown, the confusion matrix and every
misclassified case. This measures the rule-based baseline only; it is not a
result for the OpenAI scoring step.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

from eval.schema import LABELS, load_dataset, score_predictions
from src.scorer import score_enquiry

DEFAULT_DATASET = Path(__file__).resolve().parent / "data" / "cases.jsonl"


def run_baseline(path: str | Path = DEFAULT_DATASET, expected_size: int | None = None) -> dict:
    cases = load_dataset(path, expected_size=expected_size)
    predicted = [replace(c, predicted_label=score_enquiry(c.enquiry).label) for c in cases]
    result = score_predictions(predicted)
    result["misclassified"] = [
        {"id": c.id, "expected": c.expected_label, "predicted": c.predicted_label}
        for c in predicted
        if c.predicted_label != c.expected_label
    ]
    result["per_label_recall"] = {
        label: (
            stats["correct"] / stats["expected"] if stats["expected"] else None
        )
        for label, stats in result["per_label"].items()
    }
    return result


def format_report(result: dict) -> str:
    lines = [
        "Rule-based baseline evaluation (not the AI scoring step)",
        f"cases: {result['total']}  correct: {result['correct']}  "
        f"accuracy: {result['accuracy']:.3f}" if result["accuracy"] is not None else "no cases",
        "",
        "per-label recall:",
    ]
    for label in LABELS:
        stats = result["per_label"][label]
        recall = result["per_label_recall"][label]
        recall_text = f"{recall:.3f}" if recall is not None else "n/a"
        lines.append(f"  {label:<5} {stats['correct']}/{stats['expected']}  recall {recall_text}")
    lines += ["", "confusion (rows = expected, columns = predicted):"]
    lines.append("  " + " " * 6 + "".join(f"{p:>7}" for p in LABELS))
    for label in LABELS:
        lines.append(f"  {label:<6}" + "".join(f"{result['confusion'][label][p]:>7}" for p in LABELS))
    if result["misclassified"]:
        lines += ["", "misclassified:"]
        for m in result["misclassified"]:
            lines.append(f"  {m['id']}: expected {m['expected']}, predicted {m['predicted']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    paths = [a for a in argv if not a.startswith("--")]
    path = paths[0] if paths else DEFAULT_DATASET
    result = run_baseline(path)
    if "--json" in argv:
        print(json.dumps(result, indent=2))
    else:
        print(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
