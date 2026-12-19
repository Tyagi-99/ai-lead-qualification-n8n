"""Evaluation tests: run the rule-based baseline over the 50 labelled cases."""

import pytest

from eval.run_baseline import DEFAULT_DATASET, format_report, main, run_baseline
from eval.schema import LABELS


def test_baseline_runs_on_all_50_cases():
    result = run_baseline(DEFAULT_DATASET, expected_size=50)
    assert result["total"] == 50
    assert result["missing_predictions"] == 0


def test_baseline_accuracy_regression_threshold():
    # Regression guard for the rule baseline on the development set.
    # This is NOT a measurement of the OpenAI scoring step.
    result = run_baseline()
    assert result["accuracy"] >= 0.90


def test_baseline_detects_every_spam_case():
    # Missing spam would send junk to the sales team, so spam recall is checked separately.
    result = run_baseline()
    assert result["per_label_recall"]["spam"] == 1.0


@pytest.mark.parametrize("label", LABELS)
def test_baseline_per_label_recall_is_reported(label):
    result = run_baseline()
    assert 0.0 <= result["per_label_recall"][label] <= 1.0


def test_report_lists_accuracy_and_confusion():
    text = format_report(run_baseline())
    assert "accuracy" in text
    assert "confusion" in text


def test_cli_runs(capsys):
    assert main([]) == 0
    assert "Rule-based baseline" in capsys.readouterr().out
    assert main(["--json"]) == 0
    assert '"accuracy"' in capsys.readouterr().out
