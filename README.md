# AI Lead Qualification System

> **Status: active build (in progress).** This repository currently contains the local n8n/Postgres Docker Compose setup, an importable n8n workflow export (`workflows/lead-qualification.json`), the evaluation dataset validation layer, a 50-case labelled evaluation dataset, a deterministic rule-based baseline scorer, the stdlib OpenAI scoring client (`src/openai_client.py`), the HubSpot CRM v3 client (`src/hubspot_client.py`), the WhatsApp Business Cloud API client (`src/whatsapp_client.py`), the JSONL run logger and pipeline orchestrator (`src/run_log.py`), a 30-case held-out evaluation dataset (`eval/data/heldout_cases.jsonl`), the evaluation runner CLI (`eval/run_eval.py`), and a stdlib webhook receiver with signature verification and idempotency (`src/webhook_handler.py`). End-to-end live HubSpot/WhatsApp credentials testing and a live OpenAI evaluation run are still in progress; no accuracy figure is claimed for the AI scoring step until it has actually been run.

An n8n-based automation that captures website enquiries, scores and classifies them with AI, creates or updates contacts and deals in HubSpot, and sends WhatsApp alerts and follow-ups, with a log of every run.

## Planned Features

- Webhook endpoint that receives website enquiry form submissions
- Input validation and normalization of enquiry data
- AI scoring and classification (for example: hot / warm / cold / spam) with a short reason
- HubSpot CRM sync: create or update the contact and create a deal
- WhatsApp Business API alerts to the sales owner and follow-up messages to the lead
- Retries, error alerts, and a run log for every execution
- Evaluation harness that compares AI classifications against manual labels on a set of 50 test enquiries

## Architecture (planned)

```text
Website enquiry form
        |
        v
  n8n Webhook  --->  Validate & normalize  --->  OpenAI scoring (structured JSON)
                                                        |
                                                        v
                                              Route by classification
                                               /        |        \
                                              v         v         v
                                     HubSpot contact  WhatsApp   Log run
                                       + deal         alert      (errors, retries)
```

See [`workflows/README.md`](workflows/README.md) for the planned node-by-node flow.

## Evaluation Harness

`eval/schema.py` defines and validates the evaluation case format using only the Python standard library:

- `enquiry`: the test enquiry (`id`, `name`, `email`, `message`, optional `company`, `country`, `source`)
- `expected_label`: the manual label (`hot`, `warm`, `cold`, `spam`)
- optional `predicted_label`: the label produced by the AI step
- `load_dataset()`: loads a JSONL file and rejects invalid records and duplicate IDs
- `score_predictions()`: computes accuracy and a per-label breakdown, counting missing predictions as incorrect

```bash
python -m eval.schema path/to/cases.jsonl
```

### Labelled dataset

[`eval/data/cases.jsonl`](eval/data/cases.jsonl) contains 50 synthetic website enquiries with manual labels (12 hot, 13 warm, 12 cold, 13 spam). All names, companies and email addresses (`@example.com`) are fictional, and each case has a `notes` field explaining the label.

```bash
python -m eval.schema eval/data/cases.jsonl 50
```

### Held-out dataset

[`eval/data/heldout_cases.jsonl`](eval/data/heldout_cases.jsonl) contains 30 harder synthetic enquiries (8 hot, 8 warm, 7 cold, 7 spam) that were written after the baseline rules and are not used to tune them. It includes Gulf/UAE/KSA/India enquiries, polite low-budget enquiries, urgent short messages and subtle SEO / link-placement spam. IDs use the `heldout-` prefix, all emails are `@example.com`, and [`eval/test_heldout_dataset.py`](eval/test_heldout_dataset.py) checks schema validity, class balance, zero overlap with `cases.jsonl`, and that no real email domains or phone numbers are present.

### Rule-based baseline scorer

[`src/scorer.py`](src/scorer.py) classifies an enquiry as hot / warm / cold / spam with explainable keyword rules and returns the reasons behind each label. It serves as a reproducible baseline for the AI step and as a fallback when the AI step is unavailable or returns invalid output.

- `score_enquiry(enquiry)`: deterministic rules
- `build_scoring_prompt(enquiry)`: the system and user messages for the OpenAI scoring step (prompt version `2026-12-19`)
- `parse_model_output(output)`: parses the model's JSON reply (including code-fenced JSON) and rejects unknown labels
- `qualify(enquiry, model_output)`: hybrid path that uses a valid model label, falls back to the rules otherwise, and lets the rule-based spam check override the model

Run the baseline over the dataset:

```bash
python -m eval.run_baseline          # readable report
python -m eval.run_baseline --json   # machine-readable
```

Baseline result on the 50 labelled cases (measured 2026-12-19): **50/50 correct**. The rules were developed while looking at this same dataset, so this is a development-set result for the baseline only. It is **not** a result for the OpenAI scoring step, which has not been evaluated against a live model yet. See the held-out results below for a baseline measurement on unseen cases.

### Evaluation runner

[`eval/run_eval.py`](eval/run_eval.py) evaluates any labelled JSONL dataset and reports overall accuracy, per-class precision/recall/F1, the confusion matrix and every misclassified case.

```bash
python -m eval.run_eval                                   # baseline on eval/data/cases.jsonl
python -m eval.run_eval --dataset eval/data/heldout_cases.jsonl --format markdown
python -m eval.run_eval --dataset eval/data/heldout_cases.jsonl --mode compare --format json
```

- `--dataset`: JSONL path (default `eval/data/cases.jsonl`)
- `--mode baseline|openai|compare`: `openai` calls the live OpenAI scoring step and requires `OPENAI_API_KEY`; `compare` runs both side by side
- `--format text|markdown|json`

In OpenAI mode, cases that were scored by the rule fallback (API or parse failure) are counted and shown as a warning, so a fallback-heavy run is not mistaken for a live model result.

**Held-out baseline result (measured 2026-12-23):** the rule-based baseline scored **18/30 correct (accuracy 0.600)** on `eval/data/heldout_cases.jsonl`, versus 50/50 on the development set. Per-class recall was hot 5/8, warm 6/8, cold 7/7 and spam 0/7: the subtle spam messages do not contain the keywords the rules look for, and three hot enquiries phrased without the usual budget/quote keywords were labelled warm. This is a rule-based baseline measurement only. **The OpenAI scoring step has not been evaluated on the held-out set yet**, because that requires a live run with `OPENAI_API_KEY`.

### OpenAI scoring client

[`src/openai_client.py`](src/openai_client.py) calls OpenAI `/v1/chat/completions` using only the Python standard library (`urllib.request`) with `response_format: json_object`, `temperature: 0`, exponential backoff on transient HTTP 429/5xx or network errors (honoring `Retry-After`), and automatic fallback to `src/scorer.py` via `qualify_with_openai()`.

### HubSpot CRM & WhatsApp Business API clients

- [`src/hubspot_client.py`](src/hubspot_client.py): stdlib HubSpot CRM v3 client (`upsert_contact`, `create_deal_for_contact`, `sync_qualified_lead`) with retry/backoff and `Retry-After` handling. Skips `spam`, upserts contacts for `cold`/`warm`/`hot`, and creates an associated deal for `hot` and `warm` leads.
- [`src/whatsapp_client.py`](src/whatsapp_client.py): stdlib Meta WhatsApp Business Cloud API client (`send_text_message`, `notify_lead`) with phone normalization, retry/backoff, sales alerts for `hot`/`warm` leads, and optional enquirer follow-ups.

### Run logger & pipeline orchestrator

- [`src/run_log.py`](src/run_log.py): `process_enquiry()` chains scoring, HubSpot CRM sync, WhatsApp notifications, and append-only JSONL logging (`JsonlRunLogger`). Emails are stored masked/hashed (no raw tokens or unmasked emails in logs), and downstream integration failures record a `partial` run and invoke `on_error_alert`.

### Webhook receiver

[`src/webhook_handler.py`](src/webhook_handler.py) is a stdlib HTTP receiver for website enquiry submissions that feeds `process_enquiry()` in `src/run_log.py`.

- **Authentication (optional):** set `WEBHOOK_SECRET` to require either an HMAC-SHA256 signature of the raw body in `X-Webhook-Signature` (hex, optional `sha256=` prefix, checked with `hmac.compare_digest`), or the shared secret in `X-Webhook-Secret` / `Authorization: Bearer <secret>`. With `require_signature=True` only the HMAC signature is accepted. Failures return 401.
- **Parsing & validation:** accepts a flat enquiry object or `{"enquiry": {...}}`, validates it against the enquiry schema in `eval/schema.py`, and defaults `source` to `website`. Malformed JSON or invalid enquiries return 400; other methods return 405.
- **Idempotency:** uses the `Idempotency-Key` header, or a hash of the enquiry content when the header is absent. A repeated delivery of a finished enquiry returns 200 with `"duplicate": true, "skipped": true` without running the pipeline again, so retries do not double-create HubSpot deals or double-send WhatsApp alerts. A duplicate that arrives while the first is still processing returns 409. If the pipeline raises, the receiver returns 500 and releases the key so the sender's retry is processed. The store is in memory by default, or persisted to the JSON file in `WEBHOOK_IDEMPOTENCY_FILE`.
- **Responses:** 200 `{"ok": true, "run_id": ..., "status": ..., "label": ...}`; a run whose HubSpot/WhatsApp step failed is still 200 with `"status": "partial"`.

Run it locally:

```bash
WEBHOOK_SECRET=change_me python -m src.webhook_handler   # listens on 127.0.0.1:8080/webhook/enquiry
```

`make_wsgi_app()` exposes the same handler as a WSGI application. The in-memory store is per process, so multi-process deployments should use the file-backed store or move idempotency to shared storage.

## Local Setup

Prerequisites: Docker and Docker Compose.

```bash
git clone https://github.com/Tyagi-99/ai-lead-qualification-n8n.git
cd ai-lead-qualification-n8n
cp .env.example .env      # set your own values; never commit .env
docker compose up -d
```

Open n8n at http://localhost:5678.


## Error Alerts & Dead-Letter Queue (DLQ)

- **Error alert dispatcher (`src/alerts.py`):** formats `partial` / failed `RunRecord`s for Slack, Discord, or generic JSON webhooks (with optional `X-Alert-Signature` HMAC-SHA256 signing and exponential backoff retries). Only `masked_email` and `run_id` are sent — never raw lead emails.
- **Dead-letter queue & replay CLI (`src/dlq.py`):** persists failed/partial enquiries to JSONL so operators can inspect and replay them once HubSpot, WhatsApp, or OpenAI recovers:

```bash
# Inspect DLQ and run-log summary
python -m src.dlq status --dlq data/dlq.jsonl --run-log data/runs.jsonl

# Preview pending replays (dry-run by default)
python -m src.dlq replay --dlq data/dlq.jsonl

# Execute replays and append results to the run log
python -m src.dlq replay --dlq data/dlq.jsonl --run-log data/runs.jsonl --apply
```

## Dockerized Webhook Receiver

The `webhook` service in `docker-compose.yml` builds `Dockerfile` (stdlib Python 3.12-slim, non-root user, `GET /healthz` healthcheck) alongside `n8n` and `postgres`.

```bash
docker compose up -d --build
curl -s http://localhost:8080/healthz
```

## Running Tests

```bash
python -m pip install pytest
python -m pytest -q
```

Tests also run on every push through GitHub Actions (`.github/workflows/ci.yml`).

## Tech Stack

n8n · OpenAI API · HubSpot CRM · WhatsApp Business API · Webhooks · PostgreSQL · Docker · Python · Pytest · GitHub Actions

## Author

[Husain Ahmed](https://github.com/Tyagi-99) · AI Automation & Web Developer
