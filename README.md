# AI Lead Qualification System

> **Status: active build (in progress).** This repository currently contains the local n8n/Postgres Docker Compose setup, an importable n8n workflow export (`workflows/lead-qualification.json`), the evaluation dataset validation layer, a 50-case labelled evaluation dataset, a deterministic rule-based baseline scorer, the stdlib OpenAI scoring client (`src/openai_client.py`), the HubSpot CRM v3 client (`src/hubspot_client.py`), the WhatsApp Business Cloud API client (`src/whatsapp_client.py`), and the JSONL run logger and pipeline orchestrator (`src/run_log.py`). End-to-end live HubSpot/WhatsApp credentials testing and a held-out AI evaluation run are still in progress; no accuracy figure is claimed for the AI scoring step until it has actually been run.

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

Baseline result on the 50 labelled cases (measured 2026-12-19): **50/50 correct**. The rules were developed while looking at this same dataset, so this is a development-set result for the baseline only. It is **not** a result for the OpenAI scoring step, which has not been evaluated against a live model yet. A held-out set will be needed before comparing the AI step with this baseline.

### OpenAI scoring client

[`src/openai_client.py`](src/openai_client.py) calls OpenAI `/v1/chat/completions` using only the Python standard library (`urllib.request`) with `response_format: json_object`, `temperature: 0`, exponential backoff on transient HTTP 429/5xx or network errors (honoring `Retry-After`), and automatic fallback to `src/scorer.py` via `qualify_with_openai()`.

### HubSpot CRM & WhatsApp Business API clients

- [`src/hubspot_client.py`](src/hubspot_client.py): stdlib HubSpot CRM v3 client (`upsert_contact`, `create_deal_for_contact`, `sync_qualified_lead`) with retry/backoff and `Retry-After` handling. Skips `spam`, upserts contacts for `cold`/`warm`/`hot`, and creates an associated deal for `hot` and `warm` leads.
- [`src/whatsapp_client.py`](src/whatsapp_client.py): stdlib Meta WhatsApp Business Cloud API client (`send_text_message`, `notify_lead`) with phone normalization, retry/backoff, sales alerts for `hot`/`warm` leads, and optional enquirer follow-ups.

### Run logger & pipeline orchestrator

- [`src/run_log.py`](src/run_log.py): `process_enquiry()` chains scoring, HubSpot CRM sync, WhatsApp notifications, and append-only JSONL logging (`JsonlRunLogger`). Emails are stored masked/hashed (no raw tokens or unmasked emails in logs), and downstream integration failures record a `partial` run and invoke `on_error_alert`.

## Local Setup

Prerequisites: Docker and Docker Compose.

```bash
git clone https://github.com/Tyagi-99/ai-lead-qualification-n8n.git
cd ai-lead-qualification-n8n
cp .env.example .env      # set your own values; never commit .env
docker compose up -d
```

Open n8n at http://localhost:5678.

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
