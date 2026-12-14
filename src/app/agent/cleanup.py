"""Single-user cleanup for persisted runs, source records, and derived data."""

import shutil
from pathlib import Path
from typing import Any

from app.config import settings
from app.db import db


class CleanupConflict(ValueError):
    """Cleanup cannot proceed safely while work is active."""


def _owned_directory(source: dict, upload_root: Path, remote_source_root: Path) -> Path | None:
    origin = source.get("origin_kind")
    if origin == "chatbot_upload":
        root = upload_root.expanduser().resolve()
    elif origin == "submitted_url":
        root = remote_source_root.expanduser().resolve()
    else:
        # A local folder selected by a user is never owned by Fillo.
        return None
    raw_path = Path(source["path"]).expanduser()
    if raw_path.is_symlink():
        raise CleanupConflict("Refusing to remove a symlink as a managed source directory")
    try:
        path = raw_path.resolve(strict=False)
    except (KeyError, OSError, RuntimeError) as exc:
        raise CleanupConflict("The managed source path could not be resolved") from exc
    if path == root or not path.is_relative_to(root):
        raise CleanupConflict("The managed source path is outside its configured storage root")
    return path


async def _remove_source_records(
    source: dict,
    *,
    database: Any,
    upload_root: Path,
    remote_source_root: Path,
) -> None:
    source_id = source["_id"]
    job_id = source.get("job_id")
    if job_id:
        job = await database.jobs.find_one({"_id": job_id})
        if job and job.get("status") == "running":
            raise CleanupConflict("The source scan is still running; retry deletion after it stops")
        if job and job.get("status") != "deleting":
            claimed = await database.jobs.update_one(
                {"_id": job_id, "status": job.get("status")},
                {"$set": {"status": "deleting"}},
            )
            if claimed.modified_count != 1:
                current = await database.jobs.find_one({"_id": job_id})
                if not current or current.get("status") != "deleting":
                    raise CleanupConflict("The source scan changed while deletion was starting")

    await database.sources.update_one(
        {"_id": source_id}, {"$set": {"deleting": True}}
    )
    path = _owned_directory(source, upload_root, remote_source_root)
    files = await database.files.find({"source_id": source_id}, {"_id": 1}).to_list(None)
    file_ids = [record["_id"] for record in files]
    await database.pages.delete_many({
        "$or": [
            {"source_id": source_id},
            {"file_id": {"$in": file_ids}},
        ]
    })
    await database.files.delete_many({"source_id": source_id})
    await database.jobs.delete_many({"source_id": source_id})

    if path is not None and path.exists():
        if not path.is_dir():
            raise CleanupConflict("The managed source path is not a directory")
        shutil.rmtree(path)
    await database.sources.delete_one({"_id": source_id})


async def delete_agent_run_data(
    run_id: str,
    *,
    database: Any = None,
    upload_root: Path | None = None,
    remote_source_root: Path | None = None,
) -> bool:
    """Delete a run and its run-owned sources, proposal, approval, and draft image."""
    database = database or db
    upload_root = upload_root or settings.upload_root
    remote_source_root = remote_source_root or settings.remote_source_root
    run = await database.agent_runs.find_one({"_id": run_id})
    if run is None:
        return False
    if run.get("status") == "running" or (run.get("execution") or {}).get("status") == "executing":
        raise CleanupConflict("An active run cannot be deleted")

    state = run.get("status")
    if state != "deleting":
        claim = await database.agent_runs.update_one(
            {
                "_id": run_id,
                "status": state,
                "execution.status": {"$ne": "executing"},
            },
            {"$set": {"status": "deleting"}},
        )
        if claim.modified_count != 1:
            current = await database.agent_runs.find_one({"_id": run_id})
            if not current or current.get("status") != "deleting":
                raise CleanupConflict("The run changed while deletion was starting")

    screenshot = run.get("draft_screenshot_path")
    if screenshot:
        drafts_root = (upload_root.expanduser().resolve() / "drafts").resolve()
        raw_screenshot = Path(screenshot).expanduser()
        if raw_screenshot.is_symlink():
            try:
                if raw_screenshot.parent.resolve().is_relative_to(drafts_root):
                    raw_screenshot.unlink()
            except (OSError, RuntimeError) as exc:
                raise CleanupConflict("The draft screenshot path could not be removed safely") from exc
            raw_screenshot = None
        try:
            screenshot_path = raw_screenshot.resolve(strict=False) if raw_screenshot else None
        except (OSError, RuntimeError) as exc:
            raise CleanupConflict("The draft screenshot path could not be resolved") from exc
        if screenshot_path and screenshot_path.is_relative_to(drafts_root) and screenshot_path.is_file():
            raw_screenshot.unlink()

    run_assets_root = (upload_root.expanduser().resolve() / "agent-runs").resolve()
    raw_run_assets = run_assets_root / run_id
    if raw_run_assets.is_symlink():
        raise CleanupConflict("Refusing to remove a symlink as run evidence storage")
    run_assets = raw_run_assets.resolve(strict=False)
    if run_assets == run_assets_root or not run_assets.is_relative_to(run_assets_root):
        raise CleanupConflict("The run evidence path is outside its configured storage root")
    if run_assets.exists():
        if not run_assets.is_dir():
            raise CleanupConflict("Run evidence storage is not a directory")
        shutil.rmtree(run_assets)

    owned_sources = await database.sources.find({"agent_run_id": run_id}).to_list(None)
    for source in owned_sources:
        await _remove_source_records(
            source,
            database=database,
            upload_root=upload_root,
            remote_source_root=remote_source_root,
        )
    await database.agent_runs.delete_one({"_id": run_id, "status": "deleting"})
    return True


async def delete_source_data(
    source_id: str,
    *,
    database: Any = None,
    upload_root: Path | None = None,
    remote_source_root: Path | None = None,
) -> bool:
    """Delete extracted source data and erase persisted runs that cite that source."""
    database = database or db
    upload_root = upload_root or settings.upload_root
    remote_source_root = remote_source_root or settings.remote_source_root
    source = await database.sources.find_one({"_id": source_id})
    if source is None:
        return False

    dependent_runs = await database.agent_runs.find(
        {"request.source_ids": source_id}, {"_id": 1, "status": 1, "execution": 1}
    ).to_list(None)
    owner_run_id = source.get("agent_run_id")
    if owner_run_id:
        owner_run = await database.agent_runs.find_one(
            {"_id": owner_run_id}, {"_id": 1, "status": 1, "execution": 1}
        )
        if owner_run and all(row["_id"] != owner_run_id for row in dependent_runs):
            dependent_runs.append(owner_run)
    for run in dependent_runs:
        if run.get("status") == "running" or (run.get("execution") or {}).get("status") == "executing":
            raise CleanupConflict("A run using this source is active; retry deletion after it stops")

    for run in dependent_runs:
        await delete_agent_run_data(
            run["_id"], database=database, upload_root=upload_root,
            remote_source_root=remote_source_root,
        )

    source = await database.sources.find_one({"_id": source_id})
    if source is None:
        return True
    await _remove_source_records(
        source,
        database=database,
        upload_root=upload_root,
        remote_source_root=remote_source_root,
    )
    return True
