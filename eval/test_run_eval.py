"""Unit tests for the evaluation runner CLI (eval/run_eval.py). All offline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.run_eval import (
    DEFAULT_DATASET,
    compute_metrics,
    main,
    make_openai_predictor,
    run_evaluation,
)
from eval.schema import LABELS, load_dataset
from src.openai_client import OpenAIConfig, QualificationRun
from src.scorer import PROMPT_VERSION, ScoreResult

HELDOUT = Path(__file__).resolve().parent / "data" / "heldout_cases.jsonl"


def test_metrics_perfect_predictions():
    pairs = [(label, label) for label in LABELS for _ in range(2)]
    m = compute_metrics(pairs)
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    for label in LABELS:
        assert m["per_class"][label] == {
            "support": 2,
            "predicted": 2,
            "true_positive": 2,
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
        }


def test_metrics_precision_recall_f1_with_errors():
    # hot: 2 expected, 3 predicted, 1 correct -> P 1/3, R 1/2, F1 0.4
    pairs = [
        ("hot", "hot"),
        ("hot", "warm"),
        ("warm", "hot"),
        ("warm", "hot"),
        ("warm", "warm"),
    ]
    m = compute_metrics(pairs)
    hot = m["per_class"]["hot"]
    assert hot["precision"] == pytest.approx(1 / 3)
    assert hot["recall"] == pytest.approx(1 / 2)
    assert hot["f1"] == pytest.approx(0.4)
    warm = m["per_class"]["warm"]
    assert warm["precision"] == pytest.approx(1 / 2)
    assert warm["recall"] == pytest.approx(1 / 3)
    assert m["accuracy"] == pytest.approx(2 / 5)


def test_metrics_confusion_matrix_and_missing_predictions():
    pairs = [("spam", "cold"), ("spam", None), ("cold", "cold"), ("hot", "spam")]
    m = compute_metrics(pairs)
    assert m["confusion"]["spam"] == {"hot": 0, "warm": 0, "cold": 1, "spam": 0, "missing": 1}
    assert m["confusion"]["cold"]["cold"] == 1
    assert m["confusion"]["hot"]["spam"] == 1
    assert m["missing_predictions"] == 1
    assert m["correct"] == 1
    # A missing prediction hurts spam recall but is not counted as a prediction of any class.
    assert m["per_class"]["spam"]["recall"] == 0.0
    assert m["per_class"]["spam"]["precision"] == 0.0
    assert m["per_class"]["spam"]["f1"] == 0.0


def test_metrics_undefined_values_are_none():
    m = compute_metrics([("hot", "hot")])
    assert m["per_class"]["spam"]["precision"] is None
    assert m["per_class"]["spam"]["recall"] is None
    assert m["per_class"]["spam"]["f1"] is None
    empty = compute_metrics([])
    assert empty["accuracy"] is None


def test_baseline_mode_matches_development_set_baseline():
    report = run_evaluation(DEFAULT_DATASET, "baseline")
    res = report["results"]["baseline"]
    assert res["total"] == 50
    assert res["accuracy"] == 1.0
    assert res["misclassified"] == []


def test_baseline_mode_on_heldout_set_is_measured_not_perfect():
    report = run_evaluation(HELDOUT, "baseline")
    res = report["results"]["baseline"]
    assert res["total"] == 30
    assert res["correct"] + len(res["misclassified"]) == 30
    assert 0.0 <= res["accuracy"] < 1.0


def test_cli_baseline_text(capsys):
    assert main(["--dataset", str(HELDOUT)]) == 0
    out = capsys.readouterr().out
    assert "accuracy 0." in out
    assert "confusion" in out
    assert "not a result for the OpenAI scoring step" in out


def test_cli_baseline_json_and_markdown(capsys):
    assert main(["--format", "json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "baseline"
    assert set(report["results"]) == {"baseline"}
    assert set(report["results"]["baseline"]["per_class"]) == set(LABELS)

    assert main(["--format", "markdown"]) == 0
    md = capsys.readouterr().out
    assert "| Class | Precision | Recall | F1 | Support |" in md
    assert "Confusion matrix" in md


def test_cli_rejects_unknown_mode():
    with pytest.raises(SystemExit) as exc:
        main(["--mode", "gpt"])
    assert exc.value.code == 2


def test_cli_missing_dataset_returns_error(capsys, tmp_path):
    assert main(["--dataset", str(tmp_path / "missing.jsonl")]) == 1
    assert "cannot load dataset" in capsys.readouterr().err


def test_cli_openai_without_key_fails_cleanly(capsys, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert main(["--mode", "openai"]) == 2
    assert "OPENAI_API_KEY is required" in capsys.readouterr().err


def _fake_openai_factory(calls: list, fallback_ids: set[str] | None = None):
    """Deterministic stand-in for the OpenAI step: returns the manual label."""
    labels = {c.enquiry.message: (c.id, c.expected_label) for c in load_dataset(HELDOUT)}
    fallback_ids = fallback_ids or set()

    def qualify_fn(enquiry, config):
        calls.append(enquiry.message)
        case_id, label = labels[enquiry.message]
        fallback = case_id in fallback_ids
        return QualificationRun(
            result=ScoreResult(label="cold" if fallback else label, method="rules" if fallback else "model"),
            prompt_version=PROMPT_VERSION,
            model=config.model,
            attempts=1,
            latency_ms=1,
            usage={},
            fallback_error="simulated outage" if fallback else None,
        )

    return lambda: make_openai_predictor(OpenAIConfig(api_key="sk-test"), qualify_fn=qualify_fn)


def test_cli_mocked_openai_mode(capsys):
    calls: list[str] = []
    code = main(
        ["--dataset", str(HELDOUT), "--mode", "openai", "--format", "json"],
        openai_predictor_factory=_fake_openai_factory(calls),
    )
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert set(report["results"]) == {"openai"}
    assert report["results"]["openai"]["accuracy"] == 1.0
    assert report["results"]["openai"]["fallbacks"] == 0
    assert len(calls) == 30


def test_cli_mocked_openai_reports_fallbacks(capsys):
    factory = _fake_openai_factory([], fallback_ids={"heldout-017", "heldout-018"})
    assert main(["--dataset", str(HELDOUT), "--mode", "openai"], openai_predictor_factory=factory) == 0
    out = capsys.readouterr().out
    assert "fallbacks 2" in out
    assert "WARNING: 2 of 30 cases were scored by the rule fallback" in out


def test_cli_mocked_compare_mode(capsys):
    calls: list[str] = []
    code = main(
        ["--dataset", str(HELDOUT), "--mode", "compare", "--format", "json"],
        openai_predictor_factory=_fake_openai_factory(calls),
    )
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert list(report["results"]) == ["baseline", "openai"]
    assert report["results"]["baseline"]["accuracy"] < report["results"]["openai"]["accuracy"]

    code = main(
        ["--dataset", str(HELDOUT), "--mode", "compare", "--format", "markdown"],
        openai_predictor_factory=_fake_openai_factory(calls),
    )
    md = capsys.readouterr().out
    assert "## baseline" in md and "## openai" in md
