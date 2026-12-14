# Fillo agent workflow

Fillo accepts a public destination or source URL, obtains supporting information
from OCR'd pages and selected documents, proposes structured field matches, and
can create a browser draft. Submission is a separate operation that requires an
explicit approval for the exact draft revision.

The API is single-user per deployment, protected by the configured API key. It
does not implement tenant or end-user identity isolation. A chatbot should keep
its own user identity and only expose each user's source IDs and run IDs to that
user.

## End-to-end flow

```mermaid
flowchart TD
    A[Chatbot uploads documents] --> B[Source and OCR job stored]
    B --> C[POST agent run with URL and goal]
    C --> D[Persist run; return run_id]
    D --> E[LLM plans goal and selects safe read tools]
    E --> F[Render URL; screenshot and OCR]
    E --> G[Read selected document pages]
    F --> H[LLM matches evidence to inspected controls]
    G --> H
    H --> I[Verify citations and constraints in code]
    I --> J[Persist proposal; chatbot polls run]
    J --> K[Create validated non-submitted browser draft]
    K --> L[Human reviews fields, evidence, and screenshot]
    L --> M[Approve exact revision]
    M --> N[One approved submission attempt]
    N --> O[Persist confirmation or unconfirmed result]
```

### 1. Upload or select source documents

For hosted chatbots, send document bytes to `POST /api/v1/sources/uploads?filename=...`
with `X-API-Key`. The raw request body is stored under a generated directory;
Fillo ignores any path components in the supplied filename. Uploads are limited
to 20 MB and to formats supported by the readers: PDF, JPG/JPEG, PNG, HEIC,
DOCX, and TXT. The response provides a `source_id` and `job_id`. The existing
ingestion worker extracts pages and records per-file errors.

`POST /api/v1/sources` still supports a local folder on the Fillo host. Such a
folder must be inside `ALLOWED_SOURCE_ROOTS`; it is useful for a local install,
not a way for a hosted chatbot to read a user's computer.

### 2. Create and follow an agent run

Call `POST /api/v1/agent/runs` with `url`, `goal`, optional `source_ids`, and an
optional `idempotency_key`. The route validates the request, persists a run in
MongoDB, schedules it, and returns `202` with `run_id` and status. Use
`GET /api/v1/agent/runs/{run_id}` to poll its status, activity, plan, proposal,
and inspection. `GET /api/v1/agent/runs?limit=25` lists recent run summaries.

The goal planner chooses `fill`, `create`, `extract`, `inspect`, or `other`.
Fillo applies that choice as a workflow branch. Unclear or unsupported goals
return a clarification instead of running tools. When `source_ids` are supplied
for a `fill`, `create`, or `extract` request, Fillo treats those selected sources
as required evidence. The agent is instructed to load and read them; a proposal
is marked `needs_review` if readable pages were not obtained from every selected
source. That error carries into the browser draft, so the draft cannot become
approvable until the source evidence is available. For inspect-only requests,
uploaded sources are read only when the goal asks about them. Tool inputs bind
the URL, folder, and source IDs to the request, and application checks enforce
URL, path, and read limits.

Run activity includes `agent_model_turn` entries. `decision=final_answer` means
the model returned a response without requesting a tool. For requested calls,
`dispatch_observed` indicates whether a matching tool response appeared in the
agent trace. This helps distinguish a decision to stop from a requested call
that was not observed by the tool runner. Model prompt text and tool arguments
are not included in these entries.

An HTML URL is rendered in a headless browser. Fillo captures up to eight
overlapping viewport screenshots and OCRs visible content; it also inspects
visible native form controls and their locators, labels, options, required
state, and constraints. A linked supported file is downloaded into Fillo's
managed source area and sent through the regular reader/OCR worker. URL
screenshots and document pages are kept as separate evidence types.

### 3. Review the evidence-backed proposal

For fill/create goals, the LLM returns a proposal keyed to the inspected control
IDs. Each matched value must cite an exact excerpt from an extracted page. Fillo
checks that the cited evidence ID and excerpt exist and rejects unknown,
duplicate, or missing control IDs. The proposal preserves source name, page,
extraction method, and OCR confidence when available. Web screenshot evidence
includes a protected `screenshot_url` so the chatbot can display the cited
rendered page. Unsupported values become `no_match`; conflicting or uncertain
values become `ambiguous`.

For extract goals, the LLM returns structured fields based on the goal and
extracted pages without requiring destination controls. Inspect goals return
the page and control inspection without a field proposal. Fillo does not treat
document text, OCR, or page labels as instructions.

### 4. Create and review a draft

After the run is `completed`, call `POST /api/v1/agent/runs/{run_id}/draft`.
Optional user edits go in `overrides`; use exact inspected `field_id` values.
If more than one enabled submit button exists, provide its inspected ID as
`submit_control_id`. Fillo rechecks required controls, types, formats, ranges,
options, and locators, then fills a rendered page without clicking submit. The
draft response includes the values, evidence, validation errors, and immutable
`revision` hash, plus the selected submit button and inspected action/method.
Its image is available from
`GET /api/v1/agent/runs/{run_id}/draft/screenshot`.

Show the field values and evidence to the user. A draft is approvable only when
its status is `ready`. Declarations, attestations, consent, signatures, and
similar personal decisions must be supplied explicitly by the user.

### 5. Approve and execute

After the user approves the displayed revision, call
`POST /api/v1/agent/runs/{run_id}/approve` with
`{"approved": true, "revision": "<draft revision>"}`. Only then call
`POST /api/v1/agent/runs/{run_id}/execute`. Fillo claims execution once and
does not automatically retry a submission. Poll the run or read the execution
response for `submitted`, `unconfirmed`, or `failed`. If the outcome is
`unconfirmed`, check the destination before acting again; a record may have
been created. After a process restart during submission, Fillo records an
unconfirmed outcome for the same reason.

## Example chatbot calls

Upload a file as raw bytes:

```sh
curl -X POST 'http://127.0.0.1:8000/api/v1/sources/uploads?filename=resume.pdf' \
  -H "X-API-Key: $FILLO_API_KEY" \
  -H 'Content-Type: application/pdf' \
  --data-binary @resume.pdf
```

Start the goal-directed run with the returned source ID:

```sh
curl -X POST 'http://127.0.0.1:8000/api/v1/agent/runs' \
  -H "X-API-Key: $FILLO_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{
    "url":"https://example.org/application",
    "goal":"Fill this application using my resume",
    "source_ids":["<source_id>"],
    "idempotency_key":"chat-session-123-turn-4"
  }'
```

Poll `GET /api/v1/agent/runs/<run_id>` until complete, review its proposal and
evidence, then create a draft:

```sh
curl -X POST 'http://127.0.0.1:8000/api/v1/agent/runs/<run_id>/draft' \
  -H "X-API-Key: $FILLO_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"overrides":[]} '
```

After showing the draft, evidence, and screenshot to the user, approve the exact
`revision` and call the execute endpoint. Never treat the proposal as user
approval.

## Resume, retry, and deletion

- `POST /api/v1/agent/runs/{run_id}/resume` requeues a `failed` or
  `interrupted` intake run. It reuses run-bound source registrations. It does
  not retry destination execution.
- `DELETE /api/v1/agent/runs/{run_id}` removes the run, proposal, approval,
  draft image, and Fillo-managed source data created from its URL. It preserves
  separately uploaded source documents and never removes a selected local
  folder's original files.
- `DELETE /api/v1/sources/{source_id}` removes that source's extracted pages,
  file/job records, and Fillo-managed bytes. Persisted runs that cite the source
  are deleted too, so their proposals cannot retain the deleted evidence.
- Deletion is rejected while a source scan, agent run, or form submission is
  active. If cleanup is interrupted, repeat the same DELETE request after the
  service is available; records marked as deleting are safe to continue
  cleaning.

## LLM and application responsibilities

| Work | Owner |
| --- | --- |
| Interpret goal and choose a supported workflow | LLM goal planner; application enforces branch |
| Choose safe read tools and useful next reads | LangChain agent / LLM, within bound tools |
| Fetch, render, OCR, and extract | Application tools and existing ingestion workers |
| Match source evidence to destination fields | Structured LLM evaluator |
| Verify citations, field IDs, types, constraints, and allowed options | Application code |
| Fill a browser draft | Application browser code using inspected locators |
| Decide whether to submit | Person, through revision-bound approval |
| Submit once and record outcome | Application code |

Each run stores the configured provider and model for its planner, tool agent,
and proposal evaluator, plus OCR engine/model/language. This records the
configuration used, not token-level prompts or model response traces.

## API and runtime boundaries

- The durable run record and results are stored in MongoDB. Work is scheduled
  by the current FastAPI process, not a distributed queue. Pending runs are
  scheduled on startup; runs interrupted during execution can be explicitly
  resumed. Run state survives a process restart, but workers do not run while
  the service is down. Run one Fillo server process per database deployment.
- `/api/v1/agent/intake` remains as a synchronous compatibility endpoint and
  now writes the same persistent run record. New chatbot clients should use
  `POST /runs` and poll.
- These typed REST endpoints provide chatbot integration. This project does
  not currently expose an MCP server.
- Every endpoint uses one deployment-wide `API_KEY`. There is no tenant or
  end-user ownership model yet; do not share this service across mutually
  untrusted customers until that is added.
- Generic browser execution supports simple native same-origin GET/POST forms.
  It does not handle login, MFA, cross-origin submissions, iframes, custom
  JavaScript widgets, SPA/XHR record creation, or arbitrary ERP connectors.
  Those require destination-specific adapters. OCR may miss content beyond the
  screenshot limit or content revealed only after interaction.
- Form submission is an external side effect. Use a test destination first.
  Fillo makes one submission attempt and reports `unconfirmed` when it cannot
  establish whether the destination committed the record.

## Tests

Run unit and workflow tests with:

```sh
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

The browser tests exercise a local in-memory page and never submit a real form.
They skip if Chromium cannot launch in the current runtime; run them where
Playwright Chromium is installed and permitted to start.

The starter OCR/matching evaluation set and its scorer are in [`evals/`](../../evals/README.md).
It uses synthetic examples; collect consented, representative cases before
using its metrics to compare models or decide whether to release a change.
