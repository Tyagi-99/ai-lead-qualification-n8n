# Workflows

This directory contains the n8n workflow export for the AI Lead Qualification System.

## Exported workflow

- [`lead-qualification.json`](lead-qualification.json): importable n8n workflow (inactive by default) wired end-to-end with webhook verification, validation/normalization, OpenAI structured JSON scoring with retries, parse & guard fallback routing, HubSpot contact upsert, WhatsApp sales alert, and structured run logging.

## Node-by-node flow

| Step | n8n node | What it does |
| --- | --- | --- |
| 1 | **Enquiry Webhook** | Receives the enquiry form submission (`POST /webhook/lead-enquiry`). |
| 2 | **Validate & Normalize** | Verifies `X-Webhook-Secret` against `WEBHOOK_SECRET`, trims fields, lowercases the email, rejects invalid payloads, and assigns a `run_id`. |
| 3 | **Is Valid Enquiry / Respond Invalid** | Returns `400` or `401` JSON immediately for invalid or unauthorized requests. |
| 4 | **OpenAI Lead Scoring** | Calls `/v1/chat/completions` with `response_format: json_object`, `temperature: 0`, and 3 retries on failure. |
| 5 | **Parse & Guard** | Parses the model JSON response and validates `label` against `hot | warm | cold | spam`; invalid or failed responses are tagged `error` instead of guessed. |
| 6 | **Switch on Label** | Routes `hot`, `warm`, and `cold` leads to HubSpot + WhatsApp; routes `spam` and `error` directly to run logging. |
| 7 | **HubSpot Upsert Contact** | Sends the qualified lead and qualification reason to HubSpot CRM (3 retries). |
| 8 | **WhatsApp Sales Alert** | Sends the sales owner a WhatsApp Business Cloud API alert (3 retries). |
| 9 | **Format Run Log / Respond Accepted** | Builds a structured run record (`run_id`, timestamps, `label`, `reason`) and returns `200` (or `502` on scoring error) to the caller. |

## Importing into n8n

1. Start local n8n with `docker compose up -d` and set the variables from `.env.example`.
2. In the n8n UI, open **Workflows -> Import from File** and select `workflows/lead-qualification.json`.
3. Verify the environment variables (`WEBHOOK_SECRET`, `OPENAI_API_KEY`, `OPENAI_MODEL`, `HUBSPOT_ACCESS_TOKEN`, `WHATSAPP_ACCESS_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID`, `WHATSAPP_ALERT_RECIPIENT`) are available to n8n, then test with a sample `POST` request before activating.

## Evaluation

The AI scoring step will be evaluated against the 50 manually labelled test enquiries using the harness in [`eval/`](../eval).
