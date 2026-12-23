"""Evaluate lead-qualification scorers on a labelled JSONL dataset.

Usage:
    python -m eval.run_eval [--dataset PATH] [--mode baseline|openai|compare]
                           [--format text|markdown|json]

Modes:
    baseline  Deterministic rule-based scorer (src.scorer.score_enquiry). Offline.
    openai    OpenAI scoring step (src.openai_client.qualify_with_openai).
              Requires OPENAI_API_KEY; cases scored via the rule fallback are
              counted and reported so a fallback-heavy run is never mistaken
              for a live model result.
    compare   Runs both and reports them side by side.

Reports overall accuracy, per-class precision/recall/F1, the confusion matrix
and every misclassified case. Only the Python standard library is used.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

from eval.schema import LABELS, EvalCase, ValidationError, load_dataset
from src.scorer import score_enquiry

DEFAULT_DATASET = Path(__file__).resolve().parent / "data" / "cases.jsonl"
MODES = ("baseline", "openai", "compare")
FORMATS = ("text", "markdown", "json")

# A predictor maps an enquiry to (label, used_fallback).
Predictor = Callable[[Any], tuple[str, bool]]

BASELINE_NOTE = "Rule-based baseline (not a result for the OpenAI scoring step)."
OPENAI_NOTE = "OpenAI scoring step (live model call; fallbacks are counted separately)."


def baseline_predictor(enquiry: Any) -> tuple[str, bool]:
    return score_enquiry(enquiry).label, False


def make_openai_predictor(config: Any, qualify_fn: Callable[..., Any] | None = None) -> Predictor:
    if qualify_fn is None:
        from src.openai_client import qualify_with_openai

        qualify_fn = qualify_with_openai

    def predict(enquiry: Any) -> tuple[str, bool]:
        run = qualify_fn(enquiry, config)
        return run.result.label, run.fallback_error is not None

    return predict


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_metrics(pairs: list[tuple[str, str | None]]) -> dict[str, Any]:
    """Compute accuracy, per-class precision/recall/F1 and the confusion matrix.

    ``pairs`` are (expected_label, predicted_label) tuples. A prediction of
    ``None`` means the scorer produced no label; it counts as incorrect and is
    recorded in the ``missing`` column of the confusion matrix.
    """
    columns = (*LABELS, "missing")
    confusion = {label: {p: 0 for p in columns} for label in LABELS}
    for expected, predicted in pairs:
        confusion[expected][predicted if predicted is not None else "missing"] += 1

    total = len(pairs)
    correct = sum(confusion[label][label] for label in LABELS)
    missing = sum(confusion[label]["missing"] for label in LABELS)

    per_class: dict[str, dict[str, Any]] = {}
    for label in LABELS:
        tp = confusion[label][label]
        support = sum(confusion[label].values())
        predicted_count = sum(confusion[e][label] for e in LABELS)
        precision = _ratio(tp, predicted_count)
        recall = _ratio(tp, support)
        per_class[label] = {
            "support": support,
            "predicted": predicted_count,
            "true_positive": tp,
            "precision": precision,
            "recall": recall,
            "f1": _f1(precision, recall),
        }

    def _macro(key: str) -> float | None:
        values = [per_class[label][key] for label in LABELS if per_class[label][key] is not None]
        return sum(values) / len(values) if values else None

    return {
        "total": total,
        "correct": correct,
        "missing_predictions": missing,
        "accuracy": _ratio(correct, total),
        "macro_precision": _macro("precision"),
        "macro_recall": _macro("recall"),
        "macro_f1": _macro("f1"),
        "per_class": per_class,
        "confusion": confusion,
    }


def evaluate(cases: list[EvalCase], predictor: Predictor, name: str) -> dict[str, Any]:
    pairs: list[tuple[str, str | None]] = []
    misclassified: list[dict[str, Any]] = []
    fallbacks = 0
    for case in cases:
        label, used_fallback = predictor(case.enquiry)
        if label not in LABELS:
            label = None  # type: ignore[assignment]
        if used_fallback:
            fallbacks += 1
        pairs.append((case.expected_label, label))
        if label != case.expected_label:
            misclassified.append(
                {"id": case.id, "expected": case.expected_label, "predicted": label}
            )
    result = compute_metrics(pairs)
    result["name"] = name
    result["fallbacks"] = fallbacks
    result["misclassified"] = misclassified
    return result


def run_evaluation(
    dataset: str | Path = DEFAULT_DATASET,
    mode: str = "baseline",
    *,
    predictors: dict[str, Predictor] | None = None,
) -> dict[str, Any]:
    """Run the requested mode and return a report dict keyed by scorer name."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    cases = load_dataset(dataset)
    predictors = predictors or {}
    wanted = ("baseline", "openai") if mode == "compare" else (mode,)
    results = {}
    for name in wanted:
        predictor = predictors.get(name)
        if predictor is None:
            if name == "baseline":
                predictor = baseline_predictor
            else:
                raise ValueError("openai mode requires an OpenAI predictor")
        results[name] = evaluate(cases, predictor, name)
    return {"dataset": str(dataset), "mode": mode, "cases": len(cases), "results": results}


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _notes(report: dict[str, Any]) -> list[str]:
    notes = []
    for name, res in report["results"].items():
        if name == "baseline":
            notes.append(BASELINE_NOTE)
        else:
            notes.append(OPENAI_NOTE)
            if res["fallbacks"]:
                notes.append(
                    f"WARNING: {res['fallbacks']} of {res['total']} cases were scored by the "
                    "rule fallback, not the live model."
                )
    return notes


def format_text(report: dict[str, Any]) -> str:
    lines = [f"Evaluation: mode={report['mode']}  dataset={report['dataset']}  cases={report['cases']}"]
    lines += _notes(report)
    for name, res in report["results"].items():
        lines += [
            "",
            f"[{name}] accuracy {_fmt(res['accuracy'])} ({res['correct']}/{res['total']})  "
            f"macro-F1 {_fmt(res['macro_f1'])}  fallbacks {res['fallbacks']}",
            f"  {'class':<6}{'prec':>8}{'recall':>8}{'f1':>8}{'support':>9}",
        ]
        for label in LABELS:
            c = res["per_class"][label]
            lines.append(
                f"  {label:<6}{_fmt(c['precision']):>8}{_fmt(c['recall']):>8}"
                f"{_fmt(c['f1']):>8}{c['support']:>9}"
            )
        cols = (*LABELS, "missing")
        lines.append("  confusion (rows = expected, columns = predicted):")
        lines.append("  " + " " * 6 + "".join(f"{p:>8}" for p in cols))
        for label in LABELS:
            lines.append(f"  {label:<6}" + "".join(f"{res['confusion'][label][p]:>8}" for p in cols))
        if res["misclassified"]:
            lines.append("  misclassified:")
            for m in res["misclassified"]:
                lines.append(
                    f"    {m['id']}: expected {m['expected']}, predicted {m['predicted'] or 'missing'}"
                )
    return "\n".join(lines)


def format_markdown(report: dict[str, Any]) -> str:
    tick = chr(96)
    lines = [
        f"# Evaluation report ({report['mode']})",
        "",
        f"- Dataset: {tick}{report['dataset']}{tick}",
        f"- Cases: {report['cases']}",
    ]
    lines += [f"- {n}" for n in _notes(report)]
    for name, res in report["results"].items():
        lines += [
            "",
            f"## {name}",
            "",
            f"Accuracy: **{_fmt(res['accuracy'])}** ({res['correct']}/{res['total']}), "
            f"macro-F1: {_fmt(res['macro_f1'])}, fallbacks: {res['fallbacks']}",
            "",
            "| Class | Precision | Recall | F1 | Support |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for label in LABELS:
            c = res["per_class"][label]
            lines.append(
                f"| {label} | {_fmt(c['precision'])} | {_fmt(c['recall'])} | "
                f"{_fmt(c['f1'])} | {c['support']} |"
            )
        cols = (*LABELS, "missing")
        lines += [
            "",
            "Confusion matrix (rows = expected, columns = predicted):",
            "",
            "| expected \\\\ predicted | " + " | ".join(cols) + " |",
            "| --- |" + " ---: |" * len(cols),
        ]
        for label in LABELS:
            lines.append(
                f"| {label} | " + " | ".join(str(res["confusion"][label][p]) for p in cols) + " |"
            )
        lines += ["", "Misclassified cases:", ""]
        if res["misclassified"]:
            lines += ["| ID | Expected | Predicted |", "| --- | --- | --- |"]
            for m in res["misclassified"]:
                lines.append(f"| {m['id']} | {m['expected']} | {m['predicted'] or 'missing'} |")
        else:
            lines.append("None.")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.run_eval",
        description="Evaluate baseline and/or OpenAI lead scorers on a labelled JSONL dataset.",
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="path to labelled JSONL")
    parser.add_argument("--mode", choices=MODES, default="baseline")
    parser.add_argument("--format", choices=FORMATS, default="text", dest="output_format")
    return parser


def main(
    argv: list[str] | None = None,
    *,
    openai_predictor_factory: Callable[[], Predictor] | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    predictors: dict[str, Predictor] = {"baseline": baseline_predictor}
    if args.mode in ("openai", "compare"):
        try:
            if openai_predictor_factory is not None:
                predictors["openai"] = openai_predictor_factory()
            else:
                from src.openai_client import OpenAIConfig

                predictors["openai"] = make_openai_predictor(OpenAIConfig.from_env())
        except ValueError as exc:
            print(f"error: cannot run OpenAI mode: {exc}", file=sys.stderr)
            return 2
    try:
        report = run_evaluation(args.dataset, args.mode, predictors=predictors)
    except (ValidationError, OSError) as exc:
        print(f"error: cannot load dataset: {exc}", file=sys.stderr)
        return 1

    if args.output_format == "json":
        print(json.dumps(report, indent=2))
    elif args.output_format == "markdown":
        print(format_markdown(report))
    else:
        print(format_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
