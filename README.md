# Fillo

Fillo extracts information from uploaded or selected documents and public
webpages, proposes evidence-backed values for inspected form controls, and can
prepare and submit a browser form after a person approves the exact draft.
The goal-directed workflow and chatbot API are documented in
[`src/app/agentic/README.md`](src/app/agentic/README.md).
The step-by-step Postman and cURL guide is in
[`docs/postman-complete-agent-flow.md`](docs/postman-complete-agent-flow.md).

## Requirements

- Python 3.12 or newer
- MongoDB
- Playwright Chromium for rendered-page OCR, draft screenshots, and supported
  browser submissions
- Tesseract when `OCR_ENGINE=tesseract`
- `uv` to install and run the project

Readers support PDF, JPG/JPEG, PNG, HEIC, DOCX, and TXT. Other document types
are reported as unsupported or skipped. OCR uses local Tesseract by default;
`OCR_ENGINE=claude` sends scanned page images to Anthropic.

## Configure and run

Copy `.env.example` to `.env` and configure:

- `MONGO_URI`, `DB`, and `PORT` for MongoDB and the HTTP server.
- `API_KEY`: a long random key sent in the `X-API-Key` header.
- `ANTHROPIC_API_KEY` and `AGENT_MODEL`, or `AGENT_PROVIDER=ollama` with the
  relevant Ollama settings.
- `ALLOWED_SOURCE_ROOTS`: JSON array of absolute folders allowed for local
  folder scans. Hosted chatbots should upload files instead of sending client
  machine paths.
- `OCR_ENGINE`, `OCR_LANG`, and, for Claude Vision, `OCR_MODEL`.
- `UPLOAD_ROOT` and `REMOTE_SOURCE_ROOT` for managed upload and linked-file
  storage.

Then install dependencies, install Chromium, and start Fillo:

```sh
uv sync
uv run playwright install chromium
uv run fillo
```

The API docs are served at `http://127.0.0.1:<PORT>/docs`. The default server
binds to localhost. A deployment exposed to a network needs TLS and a trusted
API-key boundary. Each deployment currently has one shared API key and no
tenant or end-user ownership model.

Export the configured key for the examples below:

```sh
export FILLO_API_KEY='replace-with-the-value-from-.env'
```

## Chatbot flow

1. Upload each user-selected document with
   `POST /api/v1/sources/uploads?filename=resume.pdf`, sending the raw bytes as
   the body. The response contains `source_id` and `job_id`.
2. Start `POST /api/v1/agent/runs` with the destination/source URL, the user's
   goal, selected `source_ids`, and an optional idempotency key.
3. Poll `GET /api/v1/agent/runs/{run_id}`. Fillo returns the goal plan, tool
   activity, form inspection, and evidence-backed proposal.
4. Create a validated, non-submitted form draft with
   `POST /api/v1/agent/runs/{run_id}/draft`.
5. Show the user every proposed value, its evidence, validation status, and the
   draft screenshot. Require approval for the exact returned revision.
6. Call `POST /api/v1/agent/runs/{run_id}/approve`, then
   `POST /api/v1/agent/runs/{run_id}/execute`. Poll the run for confirmation or
   an `unconfirmed` result.

Use `POST /api/v1/agent/runs/{run_id}/resume` for failed or interrupted intake,
`GET /api/v1/agent/runs?limit=25` to list recent run summaries, and the DELETE
endpoints to remove run results or source data. The full request examples,
status meanings, tool/model responsibilities, and limits are in the
[agent workflow guide](src/app/agentic/README.md).

`POST /api/v1/agent/intake` remains as a synchronous compatibility endpoint;
it now persists its run too. New chatbot clients should use `/runs` and poll.

## Existing ingestion API

For a local installation, `POST /api/v1/sources` can scan a directory on the
Fillo host. The folder must be inside `ALLOWED_SOURCE_ROOTS`:

```sh
curl -X POST 'http://127.0.0.1:8000/api/v1/sources' \
  -H "X-API-Key: $FILLO_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"path":"/home/user/documents/application"}'
```

Poll `GET /api/v1/jobs/{job_id}`, list files with
`GET /api/v1/sources/{source_id}/files`, and read extracted pages from
`GET /api/v1/sources/{source_id}/pages?rel_path=...`. Pending jobs and agent
runs are recovered when the service starts. Run one Fillo server process per
database; current job scheduling is in-process, while run state and results
are persisted in MongoDB.

## Tests

```sh
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

Browser unit tests use a local in-memory form and do not submit to a real
destination. They skip when the runtime cannot launch Chromium.
The synthetic extraction/matching evaluation fixtures and scorer are in
[`evals/`](evals/README.md); they are a starter set, not a production benchmark.
