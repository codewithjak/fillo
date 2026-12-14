import asyncio
import logging
from pathlib import Path
import re

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import FileResponse

from app.agent.cleanup import CleanupConflict, delete_agent_run_data
from app.agent.runs import enqueue_agent_run, get_agent_run, list_agent_runs, resume_agent_run
from app.agent.workflow import approve_agent_draft, create_agent_draft, execute_approved_draft
from app.config import settings
from app.db import db
from app.ingestion.service import SourcePathError, resolve_allowed_source_root
from app.schema.index import (
    AgentApprovalRequest,
    AgentDraftRequest,
    AgentDraftResult,
    AgentRunSummary,
    AgentExecutionResult,
    AgentIntakeInput,
    AgentIntakeOutput,
    AgentRunAccepted,
    AgentRunStatus,
    DeletionResult,
)
from app.security import require_api_key

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/agent",
    tags=["agent"],
    dependencies=[Depends(require_api_key)],
)


@router.post("/runs", response_model=AgentRunAccepted, status_code=status.HTTP_202_ACCEPTED)
async def create_agent_run(body: AgentIntakeInput, request: Request) -> AgentRunAccepted:
    """Queue an intake run and return immediately with its persistent identifier."""
    if settings.agent_provider == "anthropic" and not settings.anthropic_api_key:
        raise HTTPException(503, "The intake agent is unavailable; configure ANTHROPIC_API_KEY")

    if body.source_path is not None:
        try:
            body.source_path = str(resolve_allowed_source_root(body.source_path))
        except SourcePathError as exc:
            raise HTTPException(exc.status_code, exc.detail) from exc
    await _validate_selected_sources(body.source_ids)

    try:
        run = await enqueue_agent_run(body, request.app.state.schedule_agent_run)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return AgentRunAccepted(run_id=run["_id"], status=run["status"])


@router.get("/runs", response_model=list[AgentRunSummary])
async def read_agent_runs(limit: int = 25) -> list[AgentRunSummary]:
    if not 1 <= limit <= 100:
        raise HTTPException(422, "limit must be between 1 and 100")
    return await list_agent_runs(limit=limit)


@router.get("/runs/{run_id}", response_model=AgentRunStatus)
async def read_agent_run(run_id: str) -> AgentRunStatus:
    run = await get_agent_run(run_id)
    if run is None:
        raise HTTPException(404, "Agent run not found")
    return run


@router.delete("/runs/{run_id}", response_model=DeletionResult)
async def delete_run(run_id: str) -> DeletionResult:
    try:
        deleted = await delete_agent_run_data(run_id)
    except CleanupConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    if not deleted:
        raise HTTPException(404, "Agent run not found")
    return DeletionResult(
        resource_id=run_id,
        resource_type="agent_run",
        deleted=True,
        details="Run results and Fillo-managed sources created by this run were deleted.",
    )


async def _validate_selected_sources(source_ids: list[str]) -> None:
    if not source_ids:
        return
    records = await db.sources.find(
        {"_id": {"$in": source_ids}, "deleting": {"$ne": True}}, {"_id": 1}
    ).to_list(len(source_ids))
    if len(records) != len(source_ids):
        raise HTTPException(404, "One or more selected document sources were not found")


@router.post("/runs/{run_id}/resume", response_model=AgentRunAccepted)
async def resume_run(run_id: str, request: Request) -> AgentRunAccepted:
    run = await resume_agent_run(run_id, request.app.state.schedule_agent_run)
    if run is None:
        existing = await get_agent_run(run_id)
        if existing is None:
            raise HTTPException(404, "Agent run not found")
        raise HTTPException(409, f"Agent run cannot be resumed from status {existing.status}")
    return AgentRunAccepted(run_id=run_id, status=run["status"])


@router.post("/runs/{run_id}/draft", response_model=AgentDraftResult)
async def create_draft(run_id: str, body: AgentDraftRequest) -> AgentDraftResult:
    try:
        result = await create_agent_draft(run_id, body)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    if result is None:
        raise HTTPException(404, "Agent run not found")
    return result


@router.get("/runs/{run_id}/draft/screenshot")
async def get_draft_screenshot(run_id: str):
    run = await db.agent_runs.find_one({"_id": run_id}, {"draft_screenshot_path": 1})
    if run is None:
        raise HTTPException(404, "Agent run not found")
    path_value = run.get("draft_screenshot_path")
    if not path_value:
        raise HTTPException(404, "No browser draft screenshot is available")
    root = (settings.upload_root.expanduser().resolve() / "drafts").resolve()
    path = Path(path_value).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise HTTPException(404, "Draft screenshot not found")
    return FileResponse(path, media_type="image/png", filename=f"{run_id}-draft.png")


@router.get("/runs/{run_id}/evidence/screenshots/{page}")
async def get_evidence_screenshot(run_id: str, page: int):
    if not re.fullmatch(r"[a-f0-9]{32}", run_id) or not 1 <= page <= 8:
        raise HTTPException(404, "Evidence screenshot not found")
    run = await db.agent_runs.find_one({"_id": run_id}, {"_id": 1})
    if run is None:
        raise HTTPException(404, "Agent run not found")
    root = (settings.upload_root.expanduser().resolve() / "agent-runs").resolve()
    raw_run_dir = root / run_id
    if raw_run_dir.is_symlink():
        raise HTTPException(404, "Evidence screenshot not found")
    run_dir = raw_run_dir.resolve()
    path = run_dir / f"web-page-{page}.png"
    if (
        run_dir.is_symlink()
        or not run_dir.is_relative_to(root)
        or not path.is_relative_to(run_dir)
        or not path.is_file()
    ):
        raise HTTPException(404, "Evidence screenshot not found")
    return FileResponse(path, media_type="image/png", filename=f"{run_id}-page-{page}.png")


@router.post("/runs/{run_id}/approve", response_model=AgentRunStatus)
async def approve_draft(run_id: str, body: AgentApprovalRequest) -> AgentRunStatus:
    try:
        updated = await approve_agent_draft(run_id, body.revision, body.approved)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    if updated is None:
        raise HTTPException(404, "Agent run not found")
    if not updated:
        raise HTTPException(409, "The draft changed or could not be approved")
    result = await get_agent_run(run_id)
    assert result is not None
    return result


@router.post("/runs/{run_id}/execute", response_model=AgentExecutionResult)
async def execute_draft(run_id: str) -> AgentExecutionResult:
    try:
        result = await execute_approved_draft(run_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    if result is None:
        raise HTTPException(404, "Agent run not found")
    return result


@router.post("/intake", response_model=AgentIntakeOutput)
async def agentic_intake(body: AgentIntakeInput, request: Request) -> AgentIntakeOutput:
    if settings.agent_provider == "anthropic" and not settings.anthropic_api_key:
        raise HTTPException(503, "The intake agent is unavailable; configure ANTHROPIC_API_KEY")

    source_path = None
    if body.source_path is not None:
        try:
            source_path = str(resolve_allowed_source_root(body.source_path))
        except SourcePathError as e:
            raise HTTPException(e.status_code, e.detail) from e
    await _validate_selected_sources(body.source_ids)

    try:
        if source_path is not None:
            body.source_path = source_path
        run = await enqueue_agent_run(body, request.app.state.schedule_agent_run)
    except ValueError as e:
        raise HTTPException(409, str(e)) from e

    # Keep this compatibility endpoint synchronous, but back it with the same
    # persisted run as the pollable API. New clients should use POST /runs.
    while True:
        result = await get_agent_run(run["_id"])
        if result is None:
            raise HTTPException(500, "The persisted intake run disappeared")
        if result.status == "completed":
            assert result.goal_plan is not None
            return AgentIntakeOutput(
                run_id=result.run_id,
                goal_plan=result.goal_plan,
                response=result.response or "",
                tool_activity=result.tool_activity,
                proposal=result.proposal,
                form_inspection=result.form_inspection,
            )
        if result.status in {"failed", "interrupted"}:
            logger.error("Agent intake run %s ended with status %s: %s", result.run_id,
                         result.status, result.error)
            raise HTTPException(502, "The intake agent could not complete this request")
        if result.status == "deleting":
            raise HTTPException(409, "The intake run is being deleted")
        await asyncio.sleep(0.2)
