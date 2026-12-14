import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import uvicorn
from fastapi import FastAPI

from app.config import settings
from app.db import client, db
from app.agent.runs import execute_agent_run
from app.ingestion.worker import process_source
from app.routes.agent import router as agent_router
from app.routes.route import router
from app.routes.status import router as status_router

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await client.admin.command("ping")

    await db.files.create_index([("source_id", 1), ("path", 1)], unique=True)
    await db.pages.create_index([("file_id", 1), ("page", 1)])
    await db.agent_runs.create_index([("idempotency_key", 1)], unique=True, sparse=True)
    await db.agent_runs.create_index([("status", 1), ("created_at", 1)])
    await db.sources.create_index(
        [("agent_run_id", 1), ("source_role", 1)], unique=True, sparse=True
    )
    await db.files.update_many({"status": "processing"}, {"$set": {"status": "pending"}})
    await db.jobs.update_many(
        {"status": {"$in": ["running", "incomplete"]}},
        {"$set": {"status": "pending", "recovered_at": datetime.now(timezone.utc)}},
    )
    # Older run documents predate explicit execution state. Backfill it so
    # draft and approval transitions can atomically guard against submission.
    await db.agent_runs.update_many(
        {"execution": {"$exists": False}},
        {"$set": {"execution": {"status": "not_started"}}},
    )
    await db.agent_runs.update_many(
        {"status": "running"},
        {"$set": {"status": "interrupted", "updated_at": datetime.now(timezone.utc)}},
    )
    await db.agent_runs.update_many(
        {"execution.status": "executing"},
        {"$set": {
            "execution.status": "unconfirmed",
            "execution.finished_at": datetime.now(timezone.utc),
            "execution.confirmation": (
                "Fillo stopped while the approved submission was in progress. "
                "The destination may have processed it; check there before taking action."
            ),
            "updated_at": datetime.now(timezone.utc),
        }},
    )

    tasks: dict[str, asyncio.Task] = {}
    agent_tasks: dict[str, asyncio.Task] = {}

    def schedule_job(source_id: str, job_id: str) -> None:
        current = tasks.get(job_id)
        if current is not None and not current.done():
            return
        task = asyncio.create_task(process_source(source_id, job_id))
        tasks[job_id] = task

        def finished(completed: asyncio.Task, *, key: str = job_id) -> None:
            if tasks.get(key) is completed:
                tasks.pop(key, None)
            if completed.cancelled():
                return
            error = completed.exception()
            if error is not None:
                logger.error("Document job %s stopped unexpectedly: %s", key, error,
                             exc_info=(type(error), error, error.__traceback__))

        task.add_done_callback(finished)

    app.state.schedule_job = schedule_job

    def schedule_agent_run(run_id: str) -> None:
        current = agent_tasks.get(run_id)
        if current is not None and not current.done():
            return
        task = asyncio.create_task(execute_agent_run(run_id, schedule_job))
        agent_tasks[run_id] = task

        def finished(completed: asyncio.Task, *, key: str = run_id) -> None:
            if agent_tasks.get(key) is completed:
                agent_tasks.pop(key, None)
            if completed.cancelled():
                return
            error = completed.exception()
            if error is not None:
                logger.error("Agent run %s stopped unexpectedly: %s", key, error,
                             exc_info=(type(error), error, error.__traceback__))

        task.add_done_callback(finished)

    app.state.schedule_agent_run = schedule_agent_run

    pending_jobs = await db.jobs.find(
        {"status": "pending"}, {"_id": 1, "source_id": 1}
    ).to_list(None)
    for job in pending_jobs:
        schedule_job(job["source_id"], job["_id"])

    pending_runs = await db.agent_runs.find(
        {"status": "pending"}, {"_id": 1}
    ).to_list(None)
    for run in pending_runs:
        schedule_agent_run(run["_id"])

    yield

    running_tasks = list(tasks.values()) + list(agent_tasks.values())
    for task in running_tasks:
        task.cancel()
    if running_tasks:
        await asyncio.gather(*running_tasks, return_exceptions=True)
    await client.close()


app = FastAPI(title="fillo", lifespan=lifespan)

app.include_router(router)
app.include_router(status_router)
app.include_router(agent_router)


def main() -> None:
    uvicorn.run("app.main:app", host="127.0.0.1", port=settings.PORT)


if __name__ == "__main__":
    main()
