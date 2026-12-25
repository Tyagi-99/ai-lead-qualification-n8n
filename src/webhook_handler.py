"""Webhook receiver for website enquiry submissions.

Provides a framework-independent request handler plus a small stdlib
``http.server`` entry point and a WSGI application:

* Optional authentication: HMAC-SHA256 signature of the raw body in
  ``X-Webhook-Signature`` (hex digest, optionally prefixed with ``sha256=``,
  compared with ``hmac.compare_digest``) and/or a shared secret in
  ``X-Webhook-Secret`` / ``Authorization: Bearer <secret>``.
* JSON parsing and validation against the enquiry schema in ``eval.schema``,
  accepting either a flat enquiry object (as the n8n workflow does) or
  ``{"enquiry": {...}}``.
* An idempotency guard (``Idempotency-Key`` header, or a content hash when the
  header is absent) so retried deliveries do not run the pipeline twice and
  therefore do not double-create HubSpot deals or double-send WhatsApp alerts.
* Delegates valid enquiries to ``src.run_log.process_enquiry``.

Only the Python standard library is used.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from eval.schema import Enquiry, validate_enquiry
from src.alerts import AlertConfig, build_error_alert_callback
from src.dlq import DeadLetterQueue
from src.run_log import JsonlRunLogger, RunRecord, process_enquiry

SIGNATURE_HEADER = "x-webhook-signature"
SECRET_HEADER = "x-webhook-secret"
IDEMPOTENCY_HEADER = "idempotency-key"
DEFAULT_PATH = "/webhook/enquiry"
HEALTH_PATH = "/healthz"
MAX_BODY_BYTES = 64 * 1024
MAX_IDEMPOTENCY_KEY_LENGTH = 255


def compute_signature(secret: str, body: bytes) -> str:
    """Return the hex HMAC-SHA256 of ``body`` keyed with ``secret``."""
    return hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()


def _normalize_headers(headers: Mapping[str, str] | Iterable[tuple[str, str]]) -> dict[str, str]:
    items = headers.items() if isinstance(headers, Mapping) else headers
    return {str(k).lower(): str(v) for k, v in items}


class IdempotencyStore:
    """Tracks processed webhook keys, optionally persisted to a JSON file.

    States: ``in_progress`` (pipeline running) and ``done`` (pipeline finished).
    A failed pipeline releases its key so the sender's retry can be processed.
    """

    def __init__(self, path: str | Path | None = None, ttl_s: float | None = None,
                 clock: Callable[[], float] = time.time) -> None:
        self.path = Path(path) if path is not None else None
        self.ttl_s = ttl_s
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = {}
        if self.path is not None and self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self._entries = {k: v for k, v in data.items() if isinstance(v, dict)}
            except (OSError, json.JSONDecodeError):
                self._entries = {}

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self._entries, sort_keys=True), encoding="utf-8")
        tmp.replace(self.path)

    def _expired(self, entry: dict[str, Any]) -> bool:
        if self.ttl_s is None or entry.get("state") != "done":
            return False
        return self._clock() - float(entry.get("at", 0)) > self.ttl_s

    def claim(self, key: str) -> dict[str, Any] | None:
        """Reserve ``key``. Returns None if reserved, else the existing entry."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and not self._expired(entry):
                return dict(entry)
            self._entries[key] = {"state": "in_progress", "at": self._clock()}
            self._save()
            return None

    def complete(self, key: str, response: dict[str, Any]) -> None:
        with self._lock:
            self._entries[key] = {"state": "done", "at": self._clock(), "response": response}
            self._save()

    def release(self, key: str) -> None:
        with self._lock:
            if self._entries.pop(key, None) is not None:
                self._save()

    def __len__(self) -> int:
        return len(self._entries)


@dataclass(frozen=True)
class WebhookResponse:
    status: int
    body: dict[str, Any] = field(default_factory=dict)
    headers: dict[str, str] = field(default_factory=dict)

    def to_json(self) -> bytes:
        return json.dumps(self.body, sort_keys=True).encode("utf-8")


def _error(status: int, message: str, details: list[str] | None = None, **extra: Any) -> WebhookResponse:
    body: dict[str, Any] = {"ok": False, "error": message}
    if details:
        body["details"] = details
    body.update(extra)
    headers = {"Allow": "POST"} if status == 405 else {}
    return WebhookResponse(status, body, headers)


class WebhookHandler:
    """Framework-independent enquiry webhook handler."""

    def __init__(
        self,
        *,
        secret: str | None = None,
        require_signature: bool = False,
        pipeline: Callable[..., RunRecord] = process_enquiry,
        pipeline_kwargs: Mapping[str, Any] | None = None,
        idempotency_store: IdempotencyStore | None = None,
        dlq: DeadLetterQueue | None = None,
        path: str = DEFAULT_PATH,
    ) -> None:
        self.secret = secret.strip() if secret and secret.strip() else None
        self.require_signature = require_signature
        self.pipeline = pipeline
        self.pipeline_kwargs = dict(pipeline_kwargs or {})
        self.store = idempotency_store if idempotency_store is not None else IdempotencyStore()
        self.dlq = dlq
        self.path = path

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, **kwargs: Any) -> "WebhookHandler":
        source = os.environ if env is None else env
        store_path = (source.get("WEBHOOK_IDEMPOTENCY_FILE") or "").strip() or None
        kwargs.setdefault("idempotency_store", IdempotencyStore(store_path))

        dlq_path = (source.get("DLQ_PATH") or "").strip() or None
        if dlq_path and "dlq" not in kwargs:
            kwargs["dlq"] = DeadLetterQueue(dlq_path)

        pipeline_kwargs = dict(kwargs.get("pipeline_kwargs") or {})
        run_log_path = (source.get("RUN_LOG_PATH") or "").strip() or None
        if run_log_path and "run_logger" not in pipeline_kwargs:
            pipeline_kwargs["run_logger"] = JsonlRunLogger(run_log_path)

        alert_cfg = AlertConfig.from_env(source)
        if alert_cfg is not None and "on_error_alert" not in pipeline_kwargs:
            pipeline_kwargs["on_error_alert"] = build_error_alert_callback(alert_cfg)

        if pipeline_kwargs:
            kwargs["pipeline_kwargs"] = pipeline_kwargs

        return cls(secret=source.get("WEBHOOK_SECRET"), **kwargs)

    # --- authentication -------------------------------------------------

    def _authenticate(self, headers: dict[str, str], body: bytes) -> WebhookResponse | None:
        if self.secret is None:
            if self.require_signature:
                return _error(401, "Webhook authentication is not configured")
            return None

        signature = headers.get(SIGNATURE_HEADER)
        if signature is not None:
            provided = signature.strip()
            if provided.lower().startswith("sha256="):
                provided = provided[7:]
            expected = compute_signature(self.secret, body)
            if hmac.compare_digest(provided.lower().encode(), expected.encode()):
                return None
            return _error(401, "Invalid webhook signature")

        if self.require_signature:
            return _error(401, "Missing webhook signature")

        provided_secret = headers.get(SECRET_HEADER)
        if provided_secret is None:
            auth = headers.get("authorization", "")
            if auth.lower().startswith("bearer "):
                provided_secret = auth[7:]
        if provided_secret is not None and hmac.compare_digest(
            provided_secret.strip().encode("utf-8"), self.secret.encode("utf-8")
        ):
            return None
        return _error(401, "Invalid or missing webhook secret")

    # --- parsing --------------------------------------------------------

    @staticmethod
    def _parse(body: bytes) -> tuple[Enquiry | None, WebhookResponse | None]:
        if not body.strip():
            return None, _error(400, "Empty request body")
        try:
            data = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None, _error(400, "Malformed JSON body")
        if not isinstance(data, dict):
            return None, _error(400, "Request body must be a JSON object")
        raw = data["enquiry"] if isinstance(data.get("enquiry"), dict) and set(data) <= {
            "enquiry", "idempotency_key"
        } else data
        raw = dict(raw)
        raw.pop("idempotency_key", None)
        # Match the n8n workflow: default the source to "website".
        if raw.get("source") in (None, ""):
            raw["source"] = "website"
        errors = validate_enquiry(raw)
        if errors:
            return None, _error(400, "Invalid enquiry", errors)

        def opt(key: str) -> str | None:
            value = raw.get(key)
            return value.strip() if isinstance(value, str) and value.strip() else None

        enquiry = Enquiry(
            name=raw["name"].strip(),
            email=raw["email"].strip().lower(),
            message=raw["message"].strip(),
            company=opt("company"),
            country=opt("country"),
            source=opt("source"),
        )
        return enquiry, None

    @staticmethod
    def _idempotency_key(headers: dict[str, str], enquiry: Enquiry) -> tuple[str | None, str | None]:
        header_key = headers.get(IDEMPOTENCY_HEADER)
        if header_key is not None:
            key = header_key.strip()
            if not key or len(key) > MAX_IDEMPOTENCY_KEY_LENGTH:
                return None, "Idempotency-Key must be 1-255 characters"
            return "key:" + key, None
        digest = hashlib.sha256(
            json.dumps(
                [enquiry.email, enquiry.message, enquiry.name], ensure_ascii=False
            ).encode("utf-8")
        ).hexdigest()
        return "content:" + digest, None

    # --- main entry point -----------------------------------------------

    def handle(
        self,
        method: str,
        path: str,
        headers: Mapping[str, str] | Iterable[tuple[str, str]],
        body: bytes = b"",
    ) -> WebhookResponse:
        route = path.split("?", 1)[0].rstrip("/") or "/"
        if route == HEALTH_PATH:
            if method.upper() != "GET":
                return WebhookResponse(405, {"ok": False, "error": "Method not allowed"}, {"Allow": "GET"})
            return WebhookResponse(200, {"ok": True, "service": "lead-qualification-webhook"})
        if route != (self.path.rstrip("/") or "/"):
            return _error(404, "Not found")
        if method.upper() != "POST":
            return _error(405, "Method not allowed")
        if len(body) > MAX_BODY_BYTES:
            return _error(413, "Request body too large")

        hdrs = _normalize_headers(headers)
        auth_error = self._authenticate(hdrs, body)
        if auth_error is not None:
            return auth_error

        enquiry, parse_error = self._parse(body)
        if parse_error is not None or enquiry is None:
            return parse_error or _error(400, "Invalid enquiry")

        key, key_error = self._idempotency_key(hdrs, enquiry)
        if key_error is not None or key is None:
            return _error(400, key_error or "Invalid idempotency key")

        existing = self.store.claim(key)
        if existing is not None:
            if existing.get("state") == "done":
                previous = dict(existing.get("response") or {})
                previous.update({"duplicate": True, "skipped": True})
                return WebhookResponse(200, previous)
            return _error(409, "Duplicate delivery is already being processed", duplicate=True)

        try:
            record = self.pipeline(enquiry, **self.pipeline_kwargs)
        except Exception as exc:  # noqa: BLE001 - any pipeline crash becomes a 500
            self.store.release(key)
            return _error(500, "Pipeline failed", [type(exc).__name__])

        if record.status != "ok" and self.dlq is not None:
            self.dlq.enqueue(enquiry, record)

        response = {
            "ok": True,
            "duplicate": False,
            "run_id": record.run_id,
            "status": record.status,
            "label": record.label,
        }
        self.store.complete(key, response)
        return WebhookResponse(200, response)


def make_http_handler(handler: WebhookHandler) -> type[BaseHTTPRequestHandler]:
    """Build an ``http.server`` request handler class backed by ``handler``."""

    class _Handler(BaseHTTPRequestHandler):
        server_version = "LeadQualificationWebhook/1.0"

        def _dispatch(self) -> None:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            body = self.rfile.read(min(length, MAX_BODY_BYTES + 1)) if length > 0 else b""
            if length > MAX_BODY_BYTES:
                response = _error(413, "Request body too large")
            else:
                response = handler.handle(self.command, self.path, self.headers.items(), body)
            payload = response.to_json()
            self.send_response(response.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            for name, value in response.headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(payload)

        do_POST = _dispatch
        do_GET = _dispatch
        do_PUT = _dispatch
        do_DELETE = _dispatch

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Avoid logging request lines that could contain enquiry data.
            return

    return _Handler


def make_wsgi_app(handler: WebhookHandler) -> Callable[..., list[bytes]]:
    """Return a WSGI application backed by ``handler``."""

    def app(environ: dict[str, Any], start_response: Callable[..., Any]) -> list[bytes]:
        try:
            length = int(environ.get("CONTENT_LENGTH") or 0)
        except ValueError:
            length = 0
        body = environ["wsgi.input"].read(length) if length > 0 else b""
        headers = {
            k[5:].replace("_", "-").lower(): v for k, v in environ.items() if k.startswith("HTTP_")
        }
        response = handler.handle(
            environ.get("REQUEST_METHOD", "GET"), environ.get("PATH_INFO", "/"), headers, body
        )
        payload = response.to_json()
        status_text = {
            200: "OK", 400: "Bad Request", 401: "Unauthorized", 404: "Not Found",
            405: "Method Not Allowed", 409: "Conflict", 413: "Payload Too Large",
            500: "Internal Server Error",
        }.get(response.status, "Error")
        out_headers = [("Content-Type", "application/json"), ("Content-Length", str(len(payload)))]
        out_headers += list(response.headers.items())
        start_response(f"{response.status} {status_text}", out_headers)
        return [payload]

    return app


def main() -> int:
    host = os.environ.get("WEBHOOK_HOST", "127.0.0.1")
    port = int(os.environ.get("WEBHOOK_PORT", "8080"))
    handler = WebhookHandler.from_env()
    server = ThreadingHTTPServer((host, port), make_http_handler(handler))
    print(f"Webhook receiver listening on http://{host}:{port}{handler.path}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
