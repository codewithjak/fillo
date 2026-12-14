# Run Fillo's complete agent flow from Postman

This guide walks through uploading a document, starting and polling an agent
run, reviewing a browser draft, approving that exact draft, and executing it.
The API uses `X-API-Key` authentication.

## Before you start

Start Fillo and MongoDB. Use the port configured by `PORT`; the examples below
use `3000` to match a common local setup. In Postman, create and select an
environment with these variables:

| Variable | Example value |
| --- | --- |
| `baseUrl` | `http://127.0.0.1:3000` |
| `apiKey` | Your configured API key |
| `sourceId` | Leave empty; saved after upload |
| `jobId` | Leave empty; saved after upload |
| `runId` | Leave empty; saved after starting the run |
| `revision` | Leave empty; saved after creating the draft |

For each request, add this header:

```text
X-API-Key: {{apiKey}}
```

To create a request from a cURL example, use **Import → Raw text** in Postman
and paste one request at a time. Postman may import the upload body as text; for
that request, follow the binary-body instructions in step 1. The `{{...}}`
values below are Postman environment variables. If you run the commands in a
terminal instead, replace them with actual values first.

## 1. Upload a document

Import this request, or create it manually:

```sh
curl --location --request POST '{{baseUrl}}/api/v1/sources/uploads?filename=resume.pdf' \
  --header 'X-API-Key: {{apiKey}}' \
  --header 'Content-Type: application/pdf' \
  --data-binary '@/absolute/path/to/resume.pdf'
```

In Postman, set **Body → binary** and select the document. Set `filename` to
the document's name and use its matching content type. Supported uploads are
limited to 20 MB and to PDF, DOCX, TXT, JPG/JPEG, PNG, and HEIC.

The response contains `source_id` and `job_id`. In **Scripts → Post-response**
for this request, add:

```javascript
const data = pm.response.json();
pm.environment.set("sourceId", data.source_id);
pm.environment.set("jobId", data.job_id);
```

## 2. Wait for document scanning

Create a `GET` request:

```sh
curl --location '{{baseUrl}}/api/v1/jobs/{{jobId}}' \
  --header 'X-API-Key: {{apiKey}}'
```

Send it again until the job's `status` is `completed`. Inspect the `files`
counts in the response; a completed job can still report individual file
errors. The agent request uses `sourceId`, not `jobId`.

## 3. Start the agent run

Create a `POST` request:

```sh
curl --location --request POST '{{baseUrl}}/api/v1/agent/runs' \
  --header 'X-API-Key: {{apiKey}}' \
  --header 'Content-Type: application/json' \
  --data-raw '{
    "url": "https://example.com/application",
    "goal": "Fill this application using my resume",
    "source_ids": ["{{sourceId}}"],
    "idempotency_key": "postman-demo-turn-001"
  }'
```

The API returns `202 Accepted` with a `run_id`. Save it using this Post-response
script:

```javascript
pm.environment.set("runId", pm.response.json().run_id);
```

Change the URL and goal for your task. Use a new `idempotency_key` for each
distinct request; reusing the same key intentionally reuses the previous run.

## 4. Poll and review the run

Create a `GET` request and repeat it while the run is `pending` or `running`:

```sh
curl --location '{{baseUrl}}/api/v1/agent/runs/{{runId}}' \
  --header 'X-API-Key: {{apiKey}}'
```

When `status` is `completed`, review `goal_plan`, `tool_activity`,
`form_inspection`, and `proposal`. Check each proposed value and its evidence.
If the run is `failed`, inspect `error`; failed or interrupted intake runs can
be retried with:

```sh
curl --location --request POST '{{baseUrl}}/api/v1/agent/runs/{{runId}}/resume' \
  --header 'X-API-Key: {{apiKey}}'
```

## 5. Create a draft without submitting

Create a `POST` request:

```sh
curl --location --request POST '{{baseUrl}}/api/v1/agent/runs/{{runId}}/draft' \
  --header 'X-API-Key: {{apiKey}}' \
  --header 'Content-Type: application/json' \
  --data-raw '{"overrides": []}'
```

If you need to correct a value, pass an override using the exact `field_id`
from the inspection or proposal:

```json
{
  "overrides": [
    {"field_id": "inspected-field-id", "value": "Correct value"}
  ]
}
```

If the page has multiple enabled submit buttons, also pass the chosen
`submit_control_id` from the inspection. The draft response must have
`status: "ready"` before approval. Review its values and evidence. To view the
rendered draft screenshot, send:

```sh
curl --location '{{baseUrl}}/api/v1/agent/runs/{{runId}}/draft/screenshot' \
  --header 'X-API-Key: {{apiKey}}' \
  --output draft.png
```

Save the exact draft revision from the response with this Post-response script:

```javascript
pm.environment.set("revision", pm.response.json().revision);
```

## 6. Approve the reviewed revision

Only approve after a person has reviewed the draft. Create a `POST` request:

```sh
curl --location --request POST '{{baseUrl}}/api/v1/agent/runs/{{runId}}/approve' \
  --header 'X-API-Key: {{apiKey}}' \
  --header 'Content-Type: application/json' \
  --data-raw '{
    "approved": true,
    "revision": "{{revision}}"
  }'
```

## 7. Execute the approved form

This is the step that submits the form and may create or change a record on the
destination website. Use a test destination first. Create a `POST` request with
no body:

```sh
curl --location --request POST '{{baseUrl}}/api/v1/agent/runs/{{runId}}/execute' \
  --header 'X-API-Key: {{apiKey}}'
```

The response reports `submitted`, `unconfirmed`, or `failed`. Fillo does not
automatically retry a submission. If the result is `unconfirmed`, check the
destination before taking further action.

You can retrieve the final persisted run with the polling request from step 4.
The full API and supported browser-form limitations are documented in the
[agent workflow guide](../src/app/agentic/README.md).
