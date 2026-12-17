# Workflows

> **Status: planned.** Exported n8n workflow JSON files will be added to this folder as each stage is built and tested.

## Planned flow: website enquiry -> AI scoring -> HubSpot -> WhatsApp

| Step | n8n node (planned) | What it does |
| --- | --- | --- |
| 1 | **Webhook** | Receives the enquiry form submission (POST JSON) and checks the shared webhook secret. |
| 2 | **Validate & normalize** | Trims fields, lowercases the email, rejects submissions missing a message or a valid email, and assigns a run ID. |
| 3 | **OpenAI scoring** | Sends the enquiry to the OpenAI API and asks for structured JSON: `label` (`hot`, `warm`, `cold`, `spam`), `score`, and a short `reason`. |
| 4 | **Parse & guard** | Parses the AI response; if it is invalid, routes the run to the error path instead of guessing. |
| 5 | **Switch on label** | Routes `spam` to logging only; routes `hot`, `warm`, and `cold` to CRM sync. |
| 6 | **HubSpot** | Creates or updates the contact and creates a deal with the classification and reason. |
| 7 | **WhatsApp alert** | Sends the sales owner a WhatsApp alert for qualified leads. |
| 8 | **Run log** | Records the run ID, input, classification, CRM result, and any errors. |
| 9 | **Error handling** | Retries transient failures and sends an error alert when a run still fails. |

## Evaluation

The AI scoring step will be evaluated against 50 manually labelled test enquiries using the harness in [`eval/`](../eval).
