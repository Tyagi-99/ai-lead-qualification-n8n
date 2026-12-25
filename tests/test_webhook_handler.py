"""Unit tests for the enquiry webhook receiver (src/webhook_handler.py)."""

from __future__ import annotations

import http.client
import io
import json
import threading
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer

import pytest

from src.run_log import RunRecord
from src.webhook_handler import (
    DEFAULT_PATH,
    IdempotencyStore,
    WebhookHandler,
    compute_signature,
    make_http_handler,
    make_wsgi_app,
)

SECRET = "test-webhook-secret"

VALID = {
    "name": "Test Buyer",
    "email": "Buyer01@Example.com",
    "message": "We need a quote for a HubSpot integration. Budget AED 9,000, start next week.",
    "company": "Example Trading LLC",
    "country": "UAE",
}


def make_record(status: str = "ok") -> RunRecord:
    return RunRecord(
        run_id="run-abc",
        timestamp_utc=datetime(2026, 12, 23, 5, 0, tzinfo=timezone.utc).isoformat(),
        status=status,
        source="website",
        email_hash="0" * 16,
        masked_email="b***@example.com",
        label="hot",
        scoring_method="rules",
        scoring_model=None,
        prompt_version="2026-12-19",
        scoring_attempts=0,
        scoring_latency_ms=0,
        fallback_used=False,
        hubspot_status="disabled",
        hubspot_contact_id=None,
        hubspot_deal_id=None,
        whatsapp_alert_status="disabled",
        whatsapp_followup_status="disabled",
        errors=(),
    )


class FakePipeline:
    def __init__(self, error: Exception | None = None) -> None:
        self.calls: list = []
        self.error = error

    def __call__(self, enquiry, **kwargs):
        self.calls.append(enquiry)
        if self.error is not None:
            raise self.error
        return make_record()


def body_of(payload) -> bytes:
    return json.dumps(payload).encode("utf-8")


def signed(payload, secret: str = SECRET) -> dict[str, str]:
    return {"X-Webhook-Signature": "sha256=" + compute_signature(secret, body_of(payload))}


def post(handler: WebhookHandler, payload=VALID, headers=None, **kw):
    return handler.handle("POST", kw.get("path", DEFAULT_PATH), headers or {}, body_of(payload))


def test_valid_webhook_is_processed_and_normalized():
    pipeline = FakePipeline()
    handler = WebhookHandler(pipeline=pipeline)
    resp = post(handler)
    assert resp.status == 200
    assert resp.body == {
        "ok": True, "duplicate": False, "run_id": "run-abc", "status": "ok", "label": "hot"
    }
    assert len(pipeline.calls) == 1
    enquiry = pipeline.calls[0]
    assert enquiry.email == "buyer01@example.com"
    assert enquiry.source == "website"
    assert enquiry.country == "UAE"


def test_nested_enquiry_object_is_accepted():
    pipeline = FakePipeline()
    resp = post(WebhookHandler(pipeline=pipeline), {"enquiry": VALID})
    assert resp.status == 200
    assert len(pipeline.calls) == 1


def test_default_pipeline_rules_path_runs_without_network(tmp_path):
    # Uses the real orchestrator with no external configs: rules-only, offline.
    from src.run_log import JsonlRunLogger

    logger = JsonlRunLogger(tmp_path / "runs.jsonl")
    handler = WebhookHandler(pipeline_kwargs={"run_logger": logger})
    resp = post(handler)
    assert resp.status == 200
    assert resp.body["label"] == "hot"
    assert logger.summarize()["total_runs"] == 1


# --- authentication ---------------------------------------------------------


def test_valid_signature_passes():
    handler = WebhookHandler(secret=SECRET, pipeline=FakePipeline())
    assert post(handler, headers=signed(VALID)).status == 200


def test_signature_without_prefix_passes():
    handler = WebhookHandler(secret=SECRET, pipeline=FakePipeline())
    headers = {"x-webhook-signature": compute_signature(SECRET, body_of(VALID)).upper()}
    assert post(handler, headers=headers).status == 200


def test_invalid_signature_is_rejected():
    pipeline = FakePipeline()
    handler = WebhookHandler(secret=SECRET, pipeline=pipeline)
    assert post(handler, headers=signed(VALID, "wrong-secret")).status == 401
    tampered = {"X-Webhook-Signature": signed(VALID)["X-Webhook-Signature"]}
    resp = handler.handle("POST", DEFAULT_PATH, tampered, body_of({**VALID, "name": "Other"}))
    assert resp.status == 401
    assert pipeline.calls == []


def test_shared_secret_header_and_bearer_token():
    handler = WebhookHandler(secret=SECRET, pipeline=FakePipeline())
    assert post(handler, headers={"X-Webhook-Secret": SECRET}).status == 200
    other = WebhookHandler(secret=SECRET, pipeline=FakePipeline())
    assert post(other, {**VALID, "message": "Another message"}, {"Authorization": f"Bearer {SECRET}"}).status == 200
    assert post(handler, headers={"X-Webhook-Secret": "nope"}).status == 401
    assert post(handler, headers={}).status == 401


def test_require_signature_rejects_plain_secret_header():
    handler = WebhookHandler(secret=SECRET, require_signature=True, pipeline=FakePipeline())
    assert post(handler, headers={"X-Webhook-Secret": SECRET}).status == 401
    assert post(handler, headers=signed(VALID)).status == 200


def test_from_env_reads_webhook_secret():
    handler = WebhookHandler.from_env({"WEBHOOK_SECRET": SECRET}, pipeline=FakePipeline())
    assert post(handler, headers={}).status == 401
    assert post(handler, headers={"X-Webhook-Secret": SECRET}).status == 200


# --- bad requests -------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [b"{not json", b"", b"[1, 2]", b"\xff\xfe"],
)
def test_malformed_json_returns_400(body):
    pipeline = FakePipeline()
    resp = WebhookHandler(pipeline=pipeline).handle("POST", DEFAULT_PATH, {}, body)
    assert resp.status == 400
    assert resp.body["ok"] is False
    assert pipeline.calls == []


@pytest.mark.parametrize(
    "payload",
    [
        {"email": "a@example.com", "message": "hi"},
        {**VALID, "email": "not-an-email"},
        {**VALID, "message": "   "},
        {**VALID, "phone": "+000000000"},
    ],
)
def test_validation_errors_return_400_with_details(payload):
    pipeline = FakePipeline()
    resp = post(WebhookHandler(pipeline=pipeline), payload)
    assert resp.status == 400
    assert resp.body["details"]
    assert pipeline.calls == []


def test_method_not_allowed_returns_405():
    pipeline = FakePipeline()
    resp = WebhookHandler(pipeline=pipeline).handle("GET", DEFAULT_PATH, {}, b"")
    assert resp.status == 405
    assert resp.headers["Allow"] == "POST"
    assert pipeline.calls == []


def test_unknown_path_returns_404():
    assert WebhookHandler(pipeline=FakePipeline()).handle("POST", "/other", {}, body_of(VALID)).status == 404


def test_oversized_body_returns_413():
    big = body_of({**VALID, "message": "x" * 70000})
    assert WebhookHandler(pipeline=FakePipeline()).handle("POST", DEFAULT_PATH, {}, big).status == 413


# --- idempotency --------------------------------------------------------------


def test_duplicate_idempotency_key_is_skipped():
    pipeline = FakePipeline()
    handler = WebhookHandler(pipeline=pipeline)
    headers = {"Idempotency-Key": "delivery-1"}
    first = post(handler, headers=headers)
    second = post(handler, headers=headers)
    assert first.status == 200 and first.body["duplicate"] is False
    assert second.status == 200
    assert second.body["duplicate"] is True and second.body["skipped"] is True
    assert second.body["run_id"] == "run-abc"
    assert len(pipeline.calls) == 1


def test_retried_identical_enquiry_without_key_is_deduplicated_by_content():
    pipeline = FakePipeline()
    handler = WebhookHandler(pipeline=pipeline)
    assert post(handler).status == 200
    retry = post(handler, {**VALID, "email": "buyer01@example.com"})
    assert retry.body["skipped"] is True
    assert len(pipeline.calls) == 1


def test_different_idempotency_keys_are_processed_separately():
    pipeline = FakePipeline()
    handler = WebhookHandler(pipeline=pipeline)
    post(handler, headers={"Idempotency-Key": "a"})
    post(handler, headers={"Idempotency-Key": "b"})
    assert len(pipeline.calls) == 2


def test_blank_idempotency_key_returns_400():
    assert post(WebhookHandler(pipeline=FakePipeline()), headers={"Idempotency-Key": "  "}).status == 400


def test_concurrent_duplicate_returns_409():
    store = IdempotencyStore()
    assert store.claim("key:x") is None
    handler = WebhookHandler(pipeline=FakePipeline(), idempotency_store=store)
    resp = post(handler, headers={"Idempotency-Key": "x"})
    assert resp.status == 409
    assert resp.body["duplicate"] is True


def test_file_backed_store_survives_restart(tmp_path):
    path = tmp_path / "state" / "idem.json"
    pipeline = FakePipeline()
    headers = {"Idempotency-Key": "persist-1"}
    assert post(WebhookHandler(pipeline=pipeline, idempotency_store=IdempotencyStore(path)), headers=headers).status == 200
    restarted = WebhookHandler(pipeline=pipeline, idempotency_store=IdempotencyStore(path))
    assert post(restarted, headers=headers).body["skipped"] is True
    assert len(pipeline.calls) == 1


def test_ttl_allows_reprocessing_after_expiry():
    now = [1000.0]
    store = IdempotencyStore(ttl_s=60, clock=lambda: now[0])
    pipeline = FakePipeline()
    handler = WebhookHandler(pipeline=pipeline, idempotency_store=store)
    post(handler)
    now[0] += 120
    assert post(handler).body["duplicate"] is False
    assert len(pipeline.calls) == 2


# --- failures -----------------------------------------------------------------


def test_pipeline_failure_returns_500_and_allows_retry():
    failing = FakePipeline(error=RuntimeError("boom"))
    store = IdempotencyStore()
    handler = WebhookHandler(pipeline=failing, idempotency_store=store)
    resp = post(handler)
    assert resp.status == 500
    assert resp.body["ok"] is False
    assert "boom" not in json.dumps(resp.body)  # internal error text is not leaked
    assert len(store) == 0

    ok = FakePipeline()
    handler.pipeline = ok
    retry = post(handler)
    assert retry.status == 200 and retry.body["duplicate"] is False
    assert len(ok.calls) == 1


# --- server adapters ----------------------------------------------------------


def test_http_server_end_to_end():
    pipeline = FakePipeline()
    handler = WebhookHandler(secret=SECRET, pipeline=pipeline)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_http_handler(handler))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]

    def request(method: str, headers: dict | None = None, data: bytes | None = None):
        # http.client lets the test close the connection deterministically.
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request(method, DEFAULT_PATH, body=data, headers=headers or {})
            resp = conn.getresponse()
            return resp.status, dict(resp.getheaders()), resp.read()
        finally:
            conn.close()

    try:
        status, _, payload = request("POST", signed(VALID), body_of(VALID))
        assert status == 200
        assert json.loads(payload)["label"] == "hot"
        status, headers, _ = request("GET")
        assert status == 405
        assert headers["Allow"] == "POST"
        status, _, _ = request("POST", {"X-Webhook-Secret": "wrong"}, body_of(VALID))
        assert status == 401
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert len(pipeline.calls) == 1


def test_wsgi_app():
    app = make_wsgi_app(WebhookHandler(pipeline=FakePipeline()))
    captured = {}

    def start_response(status, headers):
        captured["status"] = status

    body = body_of(VALID)
    environ = {
        "REQUEST_METHOD": "POST",
        "PATH_INFO": DEFAULT_PATH,
        "CONTENT_LENGTH": str(len(body)),
        "wsgi.input": io.BytesIO(body),
        "HTTP_CONTENT_TYPE": "application/json",
    }
    payload = b"".join(app(environ, start_response))
    assert captured["status"] == "200 OK"
    assert json.loads(payload)["ok"] is True


# --- healthz, DLQ, and env wiring --------------------------------------------


def test_healthz_endpoint_does_not_require_auth():
    handler = WebhookHandler(secret=SECRET, require_signature=True, pipeline=FakePipeline())
    resp = handler.handle("GET", "/healthz", {}, b"")
    assert resp.status == 200
    assert resp.body == {"ok": True, "service": "lead-qualification-webhook"}

    bad = handler.handle("POST", "/healthz", {}, b"")
    assert bad.status == 405
    assert bad.headers["Allow"] == "GET"


def test_partial_run_enqueues_to_dlq(tmp_path):
    from src.dlq import DeadLetterQueue

    dlq = DeadLetterQueue(tmp_path / "dlq.jsonl")
    partial_pipeline = lambda enquiry, **kw: make_record(status="partial")
    handler = WebhookHandler(pipeline=partial_pipeline, dlq=dlq)
    resp = post(handler)
    assert resp.status == 200
    assert resp.body["status"] == "partial"
    pending = dlq.list_pending()
    assert len(pending) == 1
    assert pending[0].enquiry["email"] == VALID["email"].lower()


def test_from_env_wires_dlq_run_log_and_alerts(tmp_path):
    handler = WebhookHandler.from_env({
        "WEBHOOK_SECRET": "env-secret",
        "WEBHOOK_IDEMPOTENCY_FILE": str(tmp_path / "idem.json"),
        "DLQ_PATH": str(tmp_path / "dlq.jsonl"),
        "RUN_LOG_PATH": str(tmp_path / "runs.jsonl"),
        "ALERT_WEBHOOK_URL": "https://hooks.example.com/alerts",
        "ALERT_WEBHOOK_FORMAT": "slack",
    })
    assert handler.secret == "env-secret"
    assert handler.dlq is not None
    assert "run_logger" in handler.pipeline_kwargs
    assert "on_error_alert" in handler.pipeline_kwargs
