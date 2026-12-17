# AI Lead Qualification System

> **Status: active build (in progress).** This repository currently contains the project scaffold, local development setup, and the validation layer for the evaluation harness. The n8n workflow, CRM sync, WhatsApp alerts, and evaluation results are **not finished yet** and will be added as the build progresses. No accuracy figures are claimed until the evaluation has actually been run.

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

The 50 labelled test enquiries and the evaluation results will be committed once they exist.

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
