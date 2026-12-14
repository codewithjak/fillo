"""Validated draft preparation and explicit approval transitions."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from pymongo import ReturnDocument

from app.agent.intake import _validate_destination_value
from app.agent.browser_actions import render_non_submitted_draft, submit_approved_form
from app.agent.schemas import (
    FieldProposalDraft,
    FormInspection,
    InspectedFormField,
    IntakeProposal,
)
from app.schema.index import (
    AgentDraftField,
    AgentDraftRequest,
    AgentDraftResult,
    AgentExecutionResult,
    FieldOverride,
)
from app.config import settings
from app.db import db


def build_draft_result(
    *,
    inspection: FormInspection,
    proposal: IntakeProposal,
    request: AgentDraftRequest,
    destination: str,
    created_at: datetime | None = None,
) -> AgentDraftResult:
    """Combine model matches and user edits, then revalidate all fill values."""
    errors: list[str] = []
    errors.extend(
        error
        for error in proposal.errors
        if error.startswith("Readable pages were not obtained from ")
    )
    targets = {field.field_id: field for field in inspection.fields}
    proposals = {field.field_id: field for field in proposal.fields if field.field_id}
    overrides: dict[str, FieldOverride] = {item.field_id: item for item in request.overrides}
    unknown = sorted(set(overrides) - set(targets))
    if unknown:
        errors.append("Overrides reference fields that were not inspected: " + ", ".join(unknown))

    draft_fields: list[AgentDraftField] = []
    for target in inspection.fields:
        override = overrides.get(target.field_id)
        matched = proposals.get(target.field_id)
        if override is not None:
            draft = FieldProposalDraft(
                field_id=target.field_id,
                field_name=matched.field_name if matched else _field_name(target),
                status="matched",
                value=override.value,
                form_value=override.form_value,
                form_values=override.form_values,
            )
            evidence = []
            origin = "user"
        elif matched is not None and matched.status == "matched" and not matched.validation_errors:
            draft = FieldProposalDraft(
                field_id=target.field_id,
                field_name=matched.field_name,
                status="matched",
                value=matched.value,
                form_value=matched.form_value,
                form_values=matched.form_values,
            )
            evidence = matched.evidence
            origin = "proposal"
        else:
            continue

        form_value, form_values, validation_errors = _validate_destination_value(target, draft)
        if validation_errors:
            errors.extend(f"{_field_name(target)}: {message}" for message in validation_errors)
            continue
        draft_fields.append(AgentDraftField(
            field_id=target.field_id,
            field_name=_field_name(target),
            value=draft.value or "",
            form_value=form_value,
            form_values=form_values,
            evidence=evidence,
            origin=origin,
        ))

    filled = {field.field_id for field in draft_fields}
    radio_groups: dict[str, list[InspectedFormField]] = {}
    for target in inspection.fields:
        key = target.group_id or target.group_name
        if target.type.lower() == "radio" and key:
            radio_groups.setdefault(key, []).append(target)
    radio_ids = {field.field_id for fields in radio_groups.values() for field in fields}
    for key, group in radio_groups.items():
        if any(field.required for field in group) and not any(field.field_id in filled for field in group):
            errors.append(f"Required radio group '{_field_name(group[0])}' has no selected option.")
    for target in inspection.fields:
        if target.required and target.field_id not in filled and target.field_id not in radio_ids:
            errors.append(f"Required field '{_field_name(target)}' has no validated value.")
    if not draft_fields:
        errors.append("No validated field values are available for a browser draft.")
    if inspection.status != "completed":
        errors.append("Destination inspection was partial; review all controls before creating a draft.")

    enabled_submit_controls = [item for item in inspection.submit_controls if not item.disabled]
    selected_submit = None
    if request.submit_control_id:
        selected_submit = next(
            (item for item in enabled_submit_controls if item.field_id == request.submit_control_id),
            None,
        )
        if selected_submit is None:
            errors.append("The selected submit button was not inspected or is disabled.")
    elif len(enabled_submit_controls) == 1:
        selected_submit = enabled_submit_controls[0]
    elif len(enabled_submit_controls) > 1:
        errors.append("Choose which inspected submit button Fillo should use after approval.")
    else:
        errors.append("No enabled submit button was inspected for this destination.")
    if selected_submit and (selected_submit.form_index < 0 or not selected_submit.action):
        errors.append("The selected button is not attached to an inspected native form.")
    if selected_submit and selected_submit.method.upper() not in {"GET", "POST"}:
        errors.append("The selected form uses a method unsupported by the generic browser adapter.")
    if (
        selected_submit
        and selected_submit.action
        and inspection.page_url
        and not _same_origin(selected_submit.action, inspection.page_url)
    ):
        errors.append("The selected form submits to another origin and requires a destination-specific connector.")

    serialized_fields = [field.model_dump(mode="json") for field in draft_fields]
    revision_material = json.dumps(
        {
            "destination": destination,
            "inspected_page_url": inspection.page_url,
            "fields": serialized_fields,
            "submit_control_id": selected_submit.field_id if selected_submit else None,
            "submit_button_label": selected_submit.label if selected_submit else None,
            "submit_action": selected_submit.action if selected_submit else None,
            "submit_method": selected_submit.method if selected_submit else None,
            "submit_form_index": selected_submit.form_index if selected_submit else None,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    revision = hashlib.sha256(revision_material.encode("utf-8")).hexdigest()
    return AgentDraftResult(
        status="ready" if not errors else "needs_review",
        revision=revision,
        created_at=created_at or datetime.now(timezone.utc),
        fields=draft_fields,
        submit_control_id=selected_submit.field_id if selected_submit else None,
        submit_button_label=selected_submit.label if selected_submit else None,
        submit_action=selected_submit.action if selected_submit else None,
        submit_method=selected_submit.method if selected_submit else None,
        errors=sorted(set(errors)),
    )


async def create_agent_draft(
    run_id: str,
    request: AgentDraftRequest,
    *,
    collection=None,
    renderer=render_non_submitted_draft,
) -> AgentDraftResult | None:
    """Validate user edits, fill a browser draft, and persist its review revision."""
    runs = collection or db.agent_runs
    run = await runs.find_one({"_id": run_id})
    if run is None:
        return None
    if run.get("status") != "completed":
        raise ValueError("The intake run must be completed before creating a draft")
    if (run.get("execution") or {}).get("status") not in {None, "not_started"}:
        raise ValueError("A destination submission has already started; a second draft is blocked")
    if not run.get("form_inspection") or not run.get("proposal"):
        raise ValueError("This run has no inspected destination proposal")

    inspection = FormInspection.model_validate(run["form_inspection"])
    proposal = IntakeProposal.model_validate(run["proposal"])
    destination = run["request"]["url"]
    result = build_draft_result(
        inspection=inspection,
        proposal=proposal,
        request=request,
        destination=destination,
    )
    screenshot_path = settings.upload_root.expanduser().resolve() / "drafts" / f"{run_id}-{result.revision}.png"
    previous_screenshot = run.get("draft_screenshot_path")
    if result.fields and inspection.status == "completed":
        try:
            await renderer(destination, inspection, result.fields, screenshot_path)
            result.screenshot_available = True
        except Exception as exc:
            _remove_draft_screenshot(str(screenshot_path))
            result.status = "needs_review"
            result.errors.append(f"Fillo could not create the browser draft ({type(exc).__name__}).")
    update = await runs.update_one(
        {
            "_id": run_id,
            "status": "completed",
            "execution.status": "not_started",
        },
        {
            "$set": {
                "draft": result.model_dump(mode="json"),
                "draft_screenshot_path": str(screenshot_path) if result.screenshot_available else None,
                "approved_at": None,
                "approved_revision": None,
                "updated_at": datetime.now(timezone.utc),
            }
        },
    )
    if update.modified_count != 1:
        if result.screenshot_available:
            _remove_draft_screenshot(str(screenshot_path))
        raise ValueError("The run changed while Fillo was creating the draft")
    if previous_screenshot and previous_screenshot != str(screenshot_path):
        _remove_draft_screenshot(previous_screenshot)
    return result


async def approve_agent_draft(
    run_id: str,
    revision: str,
    approved: bool,
    *,
    collection=None,
) -> bool | None:
    """Bind explicit approval to an immutable draft revision."""
    runs = collection or db.agent_runs
    run = await runs.find_one({"_id": run_id})
    if run is None:
        return None
    if run.get("status") != "completed":
        raise ValueError("Only a completed intake run can be approved")
    if (run.get("execution") or {}).get("status") not in {None, "not_started"}:
        raise ValueError("Execution has already started; this run cannot be approved again")
    draft = run.get("draft") or {}
    if draft.get("status") != "ready":
        raise ValueError("Only a ready browser draft can be approved")
    if draft.get("revision") != revision:
        raise ValueError("The approval revision does not match the current draft")
    now = datetime.now(timezone.utc)
    update = (
        {"$set": {"approved_at": now, "approved_revision": revision,
                  "updated_at": now}}
        if approved
        else {"$set": {"approved_at": None, "approved_revision": None,
                       "updated_at": now}}
    )
    result = await runs.update_one(
        {
            "_id": run_id,
            "status": "completed",
            "draft.revision": revision,
            "draft.status": "ready",
            "execution.status": "not_started",
        },
        update,
    )
    return bool(result.modified_count)


async def execute_approved_draft(
    run_id: str,
    *,
    collection=None,
    submitter=submit_approved_form,
) -> AgentExecutionResult | None:
    """Claim an approved revision once, submit it, and persist the outcome."""
    runs = collection or db.agent_runs
    current = await runs.find_one({"_id": run_id})
    if current is None:
        return None
    draft = current.get("draft") or {}
    revision = draft.get("revision")
    if current.get("status") != "completed":
        raise ValueError("Only a completed intake run can execute")
    if not revision or current.get("approved_revision") != revision or not current.get("approved_at"):
        raise ValueError("The current draft revision has not been explicitly approved")
    now = datetime.now(timezone.utc)
    claimed = await runs.find_one_and_update(
        {
            "_id": run_id,
            "status": "completed",
            "approved_revision": revision,
            "draft.revision": revision,
            "execution.status": "not_started",
        },
        {"$set": {"execution": {"status": "executing", "started_at": now}, "updated_at": now}},
        return_document=ReturnDocument.AFTER,
    )
    if claimed is None:
        raise ValueError("Execution has already started or this approval is no longer current")

    try:
        inspection = FormInspection.model_validate(claimed["form_inspection"])
        draft_fields = [
            AgentDraftField.model_validate(item) for item in claimed["draft"].get("fields", [])
        ]
        outcome = await submitter(
            claimed["request"]["url"],
            inspection,
            draft_fields,
            claimed["draft"].get("submit_control_id"),
        )
        result = AgentExecutionResult(
            status=outcome["status"],
            started_at=claimed["execution"]["started_at"],
            finished_at=datetime.now(timezone.utc),
            confirmation=outcome.get("confirmation"),
            record_reference=outcome.get("record_reference"),
        )
    except Exception as exc:
        result = AgentExecutionResult(
            status="failed",
            started_at=claimed["execution"]["started_at"],
            finished_at=datetime.now(timezone.utc),
            error=f"{type(exc).__name__}: {str(exc)[:500]}",
        )
    await runs.update_one(
        {"_id": run_id, "execution.status": "executing"},
        {"$set": {"execution": result.model_dump(mode="json"), "updated_at": datetime.now(timezone.utc)}},
    )
    return result


def _field_name(field: InspectedFormField) -> str:
    return field.label or field.placeholder or field.name or field.field_id


def _remove_draft_screenshot(path_value: str) -> None:
    root = (settings.upload_root.expanduser().resolve() / "drafts").resolve()
    raw_path = Path(path_value).expanduser()
    if raw_path.is_symlink():
        if raw_path.parent.resolve().is_relative_to(root):
            raw_path.unlink()
        return
    path = raw_path.resolve(strict=False)
    if path.is_relative_to(root) and path.is_file():
        raw_path.unlink()


def _same_origin(first: str, second: str) -> bool:
    try:
        left = urlsplit(first)
        right = urlsplit(second)
        if (
            left.scheme not in {"http", "https"}
            or right.scheme not in {"http", "https"}
            or not left.hostname
            or not right.hostname
            or left.username
            or left.password
            or right.username
            or right.password
        ):
            return False
        left_port = left.port or (443 if left.scheme == "https" else 80)
        right_port = right.port or (443 if right.scheme == "https" else 80)
        return (
            left.scheme.lower(), left.hostname.lower(), left_port
        ) == (
            right.scheme.lower(), right.hostname.lower(), right_port
        )
    except ValueError:
        return False

