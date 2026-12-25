"""JSONL dead-letter queue (DLQ) and replay CLI for failed/partial pipeline runs.

When process_enquiry finishes with status == "partial" (e.g. HubSpot or
WhatsApp failed after retries), the enquiry can be persisted to a JSONL DLQ so
operators can inspect failures and replay them once the downstream service
recovers.

Only the Python standard library is used.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from src.run_log import JsonlRunLogger, RunRecord, process_enquiry


def _enquiry_to_dict(enquiry: Any) -> dict[str, Any]:
    if isinstance(enquiry, Mapping):
        return {str(k): v for k, v in enquiry.items() if v is not None}
    if is_dataclass(enquiry) and not isinstance(enquiry, type):
        return {k: v for k, v in asdict(enquiry).items() if v is not None}
    raise TypeError(f"Unsupported enquiry type: {type(enquiry).__name__}")


@dataclass(frozen=True)
class DeadLetterEntry:
    run_id: str
    failed_at_utc: str
    status: str
    errors: tuple[str, ...]
    enquiry: dict[str, Any]
    attempts: int = 1
    replayed_at_utc: str | None = None
    replayed_run_id: str | None = None

    @property
    def is_pending(self) -> bool:
        return self.replayed_run_id is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "failed_at_utc": self.failed_at_utc,
            "status": self.status,
            "errors": list(self.errors),
            "enquiry": self.enquiry,
            "attempts": self.attempts,
            "replayed_at_utc": self.replayed_at_utc,
            "replayed_run_id": self.replayed_run_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DeadLetterEntry":
        return cls(
            run_id=str(data["run_id"]),
            failed_at_utc=str(data["failed_at_utc"]),
            status=str(data["status"]),
            errors=tuple(str(e) for e in data.get("errors", [])),
            enquiry=dict(data["enquiry"]),
            attempts=int(data.get("attempts", 1)),
            replayed_at_utc=data.get("replayed_at_utc"),
            replayed_run_id=data.get("replayed_run_id"),
        )


@dataclass(frozen=True)
class ReplaySummary:
    total_pending: int
    attempted: int
    replayed_ok: int
    still_failing: int
    dry_run: bool = False


class DeadLetterQueue:
    """File-backed JSONL dead-letter queue with atomic replay persistence."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def enqueue(self, enquiry: Any, record: RunRecord) -> DeadLetterEntry:
        entry = DeadLetterEntry(
            run_id=record.run_id,
            failed_at_utc=record.timestamp_utc,
            status=record.status,
            errors=tuple(record.errors),
            enquiry=_enquiry_to_dict(enquiry),
            attempts=1,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry.to_dict(), sort_keys=True) + "\n")
        return entry

    def list_all(self) -> list[DeadLetterEntry]:
        if not self.path.exists():
            return []
        entries: list[DeadLetterEntry] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    entries.append(DeadLetterEntry.from_dict(json.loads(stripped)))
        return entries

    def list_pending(self) -> list[DeadLetterEntry]:
        return [e for e in self.list_all() if e.is_pending]

    def summary(self) -> dict[str, Any]:
        entries = self.list_all()
        pending = [e for e in entries if e.is_pending]
        by_source: dict[str, int] = {}
        for entry in pending:
            for err in entry.errors:
                prefix = err.split(":", 1)[0].strip() or "unknown"
                by_source[prefix] = by_source.get(prefix, 0) + 1
        return {
            "total": len(entries),
            "pending": len(pending),
            "resolved": len(entries) - len(pending),
            "pending_errors_by_component": by_source,
        }

    def _write_all(self, entries: Sequence[DeadLetterEntry]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for entry in entries:
                fh.write(json.dumps(entry.to_dict(), sort_keys=True) + "\n")
        tmp.replace(self.path)

    def replay_pending(
        self,
        pipeline_fn: Callable[[dict[str, Any]], RunRecord],
        *,
        dry_run: bool = False,
        max_items: int | None = None,
        now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> ReplaySummary:
        """Replay pending DLQ entries through pipeline_fn."""
        entries = self.list_all()
        pending_count = sum(1 for e in entries if e.is_pending)
        if dry_run or pending_count == 0:
            planned = pending_count if max_items is None else min(pending_count, max(0, max_items))
            return ReplaySummary(
                total_pending=pending_count,
                attempted=planned if not dry_run else 0,
                replayed_ok=0,
                still_failing=0,
                dry_run=dry_run,
            )

        updated: list[DeadLetterEntry] = []
        attempted = 0
        replayed_ok = 0
        still_failing = 0

        for entry in entries:
            if not entry.is_pending or (max_items is not None and attempted >= max_items):
                updated.append(entry)
                continue

            attempted += 1
            now_iso = now_fn().astimezone(timezone.utc).isoformat()
            try:
                rec = pipeline_fn(entry.enquiry)
            except Exception as exc:  # noqa: BLE001
                still_failing += 1
                updated.append(
                    DeadLetterEntry(
                        run_id=entry.run_id,
                        failed_at_utc=entry.failed_at_utc,
                        status="error",
                        errors=entry.errors + (f"replay: {type(exc).__name__}: {exc}",),
                        enquiry=entry.enquiry,
                        attempts=entry.attempts + 1,
                    )
                )
                continue

            if rec.status == "ok":
                replayed_ok += 1
                updated.append(
                    DeadLetterEntry(
                        run_id=entry.run_id,
                        failed_at_utc=entry.failed_at_utc,
                        status=entry.status,
                        errors=entry.errors,
                        enquiry=entry.enquiry,
                        attempts=entry.attempts + 1,
                        replayed_at_utc=now_iso,
                        replayed_run_id=rec.run_id,
                    )
                )
            else:
                still_failing += 1
                updated.append(
                    DeadLetterEntry(
                        run_id=entry.run_id,
                        failed_at_utc=entry.failed_at_utc,
                        status=rec.status,
                        errors=tuple(rec.errors),
                        enquiry=entry.enquiry,
                        attempts=entry.attempts + 1,
                    )
                )

        self._write_all(updated)
        return ReplaySummary(
            total_pending=pending_count,
            attempted=attempted,
            replayed_ok=replayed_ok,
            still_failing=still_failing,
            dry_run=False,
        )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.dlq",
        description="Inspect and replay dead-letter queue entries for lead qualification runs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Show DLQ (and optional run-log) summary as JSON.")
    p_status.add_argument("--dlq", default=os.environ.get("DLQ_PATH", "data/dlq.jsonl"))
    p_status.add_argument("--run-log", default=os.environ.get("RUN_LOG_PATH", ""))

    p_replay = sub.add_parser("replay", help="Replay pending DLQ entries.")
    p_replay.add_argument("--dlq", default=os.environ.get("DLQ_PATH", "data/dlq.jsonl"))
    p_replay.add_argument("--run-log", default=os.environ.get("RUN_LOG_PATH", ""))
    p_replay.add_argument("--apply", action="store_true", help="Actually execute replays (default is dry-run).")
    p_replay.add_argument("--limit", type=int, default=None, help="Maximum pending entries to replay.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    dlq = DeadLetterQueue(args.dlq)

    if args.command == "status":
        out: dict[str, Any] = {"dlq": dlq.summary()}
        if args.run_log:
            out["run_log"] = JsonlRunLogger(args.run_log).summarize()
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0

    if args.command == "replay":
        run_logger = JsonlRunLogger(args.run_log) if args.run_log else None
        summary = dlq.replay_pending(
            lambda enquiry: process_enquiry(enquiry, run_logger=run_logger),
            dry_run=not args.apply,
            max_items=args.limit,
        )
        print(json.dumps(asdict(summary), indent=2, sort_keys=True))
        return 0 if summary.still_failing == 0 else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
