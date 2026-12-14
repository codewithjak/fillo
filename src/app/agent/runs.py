"""Persisted lifecycle for single-user agent intake runs."""

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Callable
from urllib.parse import urlsplit

from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError

from app.db import db
from app.config import settings
from app.schema.index import AgentIntakeInput, AgentRunStatus, AgentRunSummary

logger = logging.getLogger(__name__)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class PersistedActivity(list):
    """Keep tool progress visible while the request-scoped agent is still running."""

    def __init__(self, run_id: str, collection: Any):
        super().__init__()
        self.run_id = run_id
        self.collection = collection
        self.pending: list[asyncio.Task] = []

    def append(self, item) -> None:
        super().append(item)
        self.pending.append(asyncio.create_task(self.collection.update_one(
            {"_id": self.run_id, "status": "running"},
            {"$push": {"tool_activity": item}, "$set": {"updated_at": utc_now()}},
        )))

    async def flush(self) -> None:
        if self.pending:
            pending, self.pending = self.pending, []
            await asyncio.gather(*pending, return_exceptions=True)


def make_run_record(request: AgentIntakeInput, *, run_id: str | None = None) -> dict[str, Any]:
    """Create the DB representation without scheduling any work."""
    now = utc_now()
    record: dict[str, Any] = {
        "_id": run_id or uuid.uuid4().hex,
        "status": "pending",
        "request": {
            "url": str(request.url),
            "goal": request.goal,
            "source_path": request.source_path,
            "source_ids": request.source_ids,
        },
        # Every run starts with an explicit execution state so draft/approval
        # updates can use a compare-and-set guard against concurrent submit.
        "execution": {"status": "not_started"},
        "tool_activity": [],
        "model_provenance": {
            "goal_planner_provider": settings.agent_provider,
            "goal_planner_model": settings.ollama_model if settings.agent_provider == "ollama" else settings.agent_model,
            "tool_agent_provider": settings.agent_provider,
            "tool_agent_model": settings.ollama_model if settings.agent_provider == "ollama" else settings.agent_model,
            "proposal_evaluator_provider": settings.agent_provider,
            "proposal_evaluator_model": settings.ollama_model if settings.agent_provider == "ollama" else settings.agent_model,
            "ocr_engine": settings.ocr_engine,
            "ocr_model": settings.ocr_model if settings.ocr_engine == "claude" else None,
            "ocr_language": settings.ocr_lang if settings.ocr_engine == "tesseract" else None,
        },
        "created_at": now,
        "updated_at": now,
    }
    if request.idempotency_key:
        record["idempotency_key"] = request.idempotency_key
    return record


async def enqueue_agent_run(
    request: AgentIntakeInput,
    schedule: Callable[[str], None],
    *,
    collection: Any = None,
) -> dict[str, Any]:
    """Persist a run before scheduling it; repeated idempotency keys reuse it."""
    runs = collection or db.agent_runs
    if request.idempotency_key:
        existing = await runs.find_one({"idempotency_key": request.idempotency_key})
        if existing:
            if existing.get("request") != {
                "url": str(request.url),
                "goal": request.goal,
                "source_path": request.source_path,
                "source_ids": request.source_ids,
            }:
                raise ValueError("The idempotency key is already used for a different request")
            if existing.get("status") == "pending":
                schedule(existing["_id"])
            return existing

    record = make_run_record(request)
    try:
        await runs.insert_one(record)
    except DuplicateKeyError:
        if not request.idempotency_key:
            raise
        existing = await runs.find_one({"idempotency_key": request.idempotency_key})
        if existing is None:
            raise
        if existing.get("request") != record["request"]:
            raise ValueError("The idempotency key is already used for a different request")
        if existing.get("status") == "pending":
            schedule(existing["_id"])
        return existing

    schedule(record["_id"])
    return record


async def resume_agent_run(
    run_id: str,
    schedule: Callable[[str], None],
    *,
    collection: Any = None,
) -> dict[str, Any] | None:
    """Retry a failed/interrupted run from its persisted request."""
    runs = collection or db.agent_runs
    now = utc_now()
    result = await runs.find_one_and_update(
        {"_id": run_id, "status": {"$in": ["failed", "interrupted"]}},
        {
            "$set": {"status": "pending", "updated_at": now},
            "$unset": {
                "error": "", "finished_at": "", "started_at": "", "goal_plan": "",
                "response": "", "proposal": "", "form_inspection": "", "tool_activity": "",
                "draft": "", "draft_screenshot_path": "", "approved_at": "",
                "approved_revision": "",
            },
        },
        return_document=ReturnDocument.AFTER,
    )
    if result is not None:
        schedule(run_id)
        return result

    current = await runs.find_one({"_id": run_id})
    if current and current.get("status") == "pending":
        schedule(run_id)
        return current
    if current and current.get("status") == "running":
        return current
    return None


async def execute_agent_run(
    run_id: str,
    schedule_scan_job: Callable[[str, str], None],
    *,
    collection: Any = None,
    runner: Callable[..., Any] | None = None,
) -> None:
    """Run a persisted request and store its structured result or failure."""
    runs = collection or db.agent_runs
    run = await runs.find_one_and_update(
        {"_id": run_id, "status": "pending"},
        {
            "$set": {"status": "running", "started_at": utc_now(), "updated_at": utc_now()},
            "$unset": {"error": "", "finished_at": ""},
        },
        return_document=ReturnDocument.AFTER,
    )
    if run is None:
        return

    try:
        if runner is None:
            from app.agent.intake import run_intake_agent

            runner = run_intake_agent
        activity = PersistedActivity(run_id, runs)
        plan, response, proposal, inspection = await runner(
            run_id=run_id,
            url=run["request"]["url"],
            goal=run["request"]["goal"],
            source_path=run["request"].get("source_path"),
            source_ids=run["request"].get("source_ids", []),
            schedule_job=schedule_scan_job,
            activity=activity,
        )
        await activity.flush()
        await runs.update_one(
            {"_id": run_id, "status": "running"},
            {
                "$set": {
                    "status": "completed",
                    "goal_plan": plan.model_dump(),
                    "response": response,
                    "proposal": proposal.model_dump() if proposal is not None else None,
                    "form_inspection": inspection.model_dump() if inspection is not None else None,
                    "tool_activity": list(activity),
                    "updated_at": utc_now(),
                    "finished_at": utc_now(),
                }
            },
        )
    except asyncio.CancelledError:
        if "activity" in locals():
            await asyncio.shield(activity.flush())
        await runs.update_one(
            {"_id": run_id, "status": "running"},
            {"$set": {"status": "interrupted", "updated_at": utc_now()}},
        )
        raise
    except Exception as exc:
        if "activity" in locals():
            await activity.flush()
        logger.exception("Agent run %s failed", run_id)
        await runs.update_one(
            {"_id": run_id, "status": "running"},
            {
                "$set": {
                    "status": "failed",
                    "error": str(exc)[:1000],
                    "updated_at": utc_now(),
                    "finished_at": utc_now(),
                }
            },
        )


async def get_agent_run(run_id: str, *, collection: Any = None) -> AgentRunStatus | None:
    runs = collection or db.agent_runs
    record = await runs.find_one({"_id": run_id})
    if record is None:
        return None
    record["run_id"] = record.pop("_id")
    return AgentRunStatus.model_validate(record)


async def list_agent_runs(
    *, limit: int = 25, collection: Any = None
) -> list[AgentRunSummary]:
    """List recent run summaries for a chatbot or single-user client."""
    runs = collection or db.agent_runs
    cursor = runs.find(
        {},
        {
            "_id": 1,
            "status": 1,
            "created_at": 1,
            "updated_at": 1,
            "request.goal": 1,
            "request.url": 1,
            "goal_plan.action": 1,
            "execution.status": 1,
        },
    ).sort("created_at", -1).limit(limit)
    records = await cursor.to_list(length=limit)
    summaries = []
    for record in records:
        summaries.append(AgentRunSummary(
            run_id=record["_id"],
            status=record["status"],
            created_at=record["created_at"],
            updated_at=record.get("updated_at"),
            goal=(record.get("request") or {}).get("goal", ""),
            destination_host=(
                urlsplit((record.get("request") or {}).get("url", "")).hostname
                or None
            ),
            action=(record.get("goal_plan") or {}).get("action"),
            execution_status=(record.get("execution") or {}).get("status"),
        ))
    return summaries

