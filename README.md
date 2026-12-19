# AI Lead Qualification System

> **Status: active build (in progress).** This repository currently contains the project scaffold, local development setup, the evaluation dataset validation layer, a 50-case labelled evaluation dataset, and a deterministic rule-based baseline scorer. The n8n workflow, OpenAI scoring step, CRM sync and WhatsApp alerts are **not finished yet** and will be added as the build progresses. No accuracy figure is claimed for the AI scoring step until it has actually been run.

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

Baseline result on the 50 labelled cases (measured 2026-12-19): **50/50 correct**. The rules were developed while looking at this same dataset, so this is a development-set result for the baseline only. It is **not** a result for the OpenAI scoring step, which has not been built or evaluated yet. A held-out set will be needed before comparing the AI step with this baseline.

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
