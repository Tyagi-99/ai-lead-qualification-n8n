"""Tests for the JSONL dead-letter queue and replay CLI (src/dlq.py)."""

from __future__ import annotations

import json
from pathlib import Path

from eval.schema import Enquiry
from src.dlq import DeadLetterQueue, main
from src.run_log import JsonlRunLogger, RunRecord, hash_email, mask_email, process_enquiry


def _make_record(run_id: str, status: str, errors: tuple[str, ...] = ()) -> RunRecord:
    email = "omar@example.com"
    return RunRecord(
        run_id=run_id,
        timestamp_utc="2026-12-25T06:00:00+00:00",
        status=status,
        source="website",
        email_hash=hash_email(email),
        masked_email=mask_email(email),
        label="hot",
        scoring_method="rules",
        scoring_model=None,
        prompt_version="v1",
        scoring_attempts=0,
        scoring_latency_ms=0,
        fallback_used=False,
        hubspot_status="error" if errors else "synced",
        hubspot_contact_id=None,
        hubspot_deal_id=None,
        whatsapp_alert_status="disabled",
        whatsapp_followup_status="disabled",
        errors=errors,
    )


def _sample_enquiry(email: str = "omar@example.com") -> Enquiry:
    return Enquiry(
        name="Omar Hassan",
        email=email,
        company="Gulf Logistics",
        country="UAE",
        source="website",
        message="Need automated CRM lead routing for 500 monthly enquiries, budget $8k.",
    )


def test_dlq_enqueue_list_and_summary(tmp_path: Path) -> None:
    dlq = DeadLetterQueue(tmp_path / "dlq.jsonl")
    assert dlq.list_all() == []
    assert dlq.summary()["pending"] == 0

    dlq.enqueue(_sample_enquiry(), _make_record("run-1", "partial", ("hubspot: HTTP 503",)))
    dlq.enqueue(
        _sample_enquiry("sara@example.com"),
        _make_record("run-2", "partial", ("whatsapp: timeout", "hubspot: HTTP 502")),
    )

    assert len(dlq.list_pending()) == 2
    summary = dlq.summary()
    assert summary["total"] == 2
    assert summary["pending"] == 2
    assert summary["resolved"] == 0
    assert summary["pending_errors_by_component"] == {"hubspot": 2, "whatsapp": 1}


def test_dlq_replay_resolves_ok_and_keeps_failing(tmp_path: Path) -> None:
    dlq = DeadLetterQueue(tmp_path / "dlq.jsonl")
    dlq.enqueue(_sample_enquiry("ok@example.com"), _make_record("run-1", "partial", ("hubspot: 503",)))
    dlq.enqueue(_sample_enquiry("fail@example.com"), _make_record("run-2", "partial", ("whatsapp: 500",)))

    # Dry run does not mutate
    dry = dlq.replay_pending(lambda e: _make_record("unused", "ok"), dry_run=True)
    assert dry.dry_run is True
    assert dry.total_pending == 2
    assert dry.attempted == 0
    assert len(dlq.list_pending()) == 2

    def fake_pipeline(enquiry: dict) -> RunRecord:
        if enquiry["email"] == "ok@example.com":
            return _make_record("run-1-ok", "ok")
        return _make_record("run-2-still-bad", "partial", ("whatsapp: 503",))

    res = dlq.replay_pending(fake_pipeline)
    assert res.total_pending == 2
    assert res.attempted == 2
    assert res.replayed_ok == 1
    assert res.still_failing == 1

    all_entries = dlq.list_all()
    assert len(all_entries) == 2
    assert all_entries[0].is_pending is False
    assert all_entries[0].replayed_run_id == "run-1-ok"
    assert all_entries[0].attempts == 2
    assert all_entries[1].is_pending is True
    assert all_entries[1].attempts == 2
    assert all_entries[1].errors == ("whatsapp: 503",)


def test_dlq_replay_respects_max_items_and_catches_exceptions(tmp_path: Path) -> None:
    dlq = DeadLetterQueue(tmp_path / "dlq.jsonl")
    dlq.enqueue(_sample_enquiry("a@example.com"), _make_record("r1", "partial", ("hubspot: 500",)))
    dlq.enqueue(_sample_enquiry("b@example.com"), _make_record("r2", "partial", ("hubspot: 500",)))

    def boom(_enquiry: dict) -> RunRecord:
        raise RuntimeError("network down")

    res = dlq.replay_pending(boom, max_items=1)
    assert res.attempted == 1
    assert res.still_failing == 1
    entries = dlq.list_all()
    assert entries[0].attempts == 2
    assert any("RuntimeError: network down" in e for e in entries[0].errors)
    assert entries[1].attempts == 1


def test_dlq_cli_status_and_replay_apply(tmp_path: Path, capsys) -> None:
    dlq_path = tmp_path / "dlq.jsonl"
    log_path = tmp_path / "runs.jsonl"
    dlq = DeadLetterQueue(dlq_path)
    dlq.enqueue(_sample_enquiry(), _make_record("run-fail", "partial", ("hubspot: 503",)))

    # Seed one run in run_log
    process_enquiry(_sample_enquiry(), run_logger=JsonlRunLogger(log_path))

    rc_status = main(["status", "--dlq", str(dlq_path), "--run-log", str(log_path)])
    assert rc_status == 0
    out_status = json.loads(capsys.readouterr().out)
    assert out_status["dlq"]["pending"] == 1
    assert out_status["run_log"]["total_runs"] == 1

    rc_replay = main(["replay", "--dlq", str(dlq_path), "--run-log", str(log_path), "--apply"])
    assert rc_replay == 0
    out_replay = json.loads(capsys.readouterr().out)
    assert out_replay["replayed_ok"] == 1
    assert out_replay["still_failing"] == 0
    assert dlq.list_pending() == []
    assert JsonlRunLogger(log_path).summarize()["total_runs"] == 2
