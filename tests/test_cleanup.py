import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from app.agent.cleanup import CleanupConflict, delete_agent_run_data, delete_source_data


def _get_path(record, dotted):
    value = record
    for part in dotted.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    return value


def _matches(record, query):
    for key, expected in query.items():
        if key == "$or":
            if not any(_matches(record, condition) for condition in expected):
                return False
            continue
        actual = _get_path(record, key)
        if isinstance(expected, dict):
            if "$ne" in expected and actual == expected["$ne"]:
                return False
            if "$in" in expected and actual not in expected["$in"]:
                return False
        elif isinstance(actual, list):
            if expected not in actual:
                return False
        elif actual != expected:
            return False
    return True


class MemoryCursor:
    def __init__(self, rows):
        self.rows = rows

    async def to_list(self, length=None):
        return copy.deepcopy(self.rows[:length] if length is not None else self.rows)


class MemoryCollection:
    def __init__(self, records=()):
        self.records = {item["_id"]: copy.deepcopy(item) for item in records}

    async def find_one(self, query, projection=None):
        for row in self.records.values():
            if _matches(row, query):
                return copy.deepcopy(row)
        return None

    def find(self, query, projection=None):
        return MemoryCursor([row for row in self.records.values() if _matches(row, query)])

    async def update_one(self, query, update):
        for row in self.records.values():
            if _matches(row, query):
                before = copy.deepcopy(row)
                row.update(copy.deepcopy(update.get("$set", {})))
                return SimpleNamespace(modified_count=int(before != row))
        return SimpleNamespace(modified_count=0)

    async def delete_one(self, query):
        for key, row in list(self.records.items()):
            if _matches(row, query):
                del self.records[key]
                return SimpleNamespace(deleted_count=1)
        return SimpleNamespace(deleted_count=0)

    async def delete_many(self, query):
        keys = [key for key, row in self.records.items() if _matches(row, query)]
        for key in keys:
            del self.records[key]
        return SimpleNamespace(deleted_count=len(keys))


def database_with(**collections):
    names = ("agent_runs", "sources", "jobs", "files", "pages")
    return SimpleNamespace(**{
        name: collections.get(name, MemoryCollection()) for name in names
    })


class CleanupTests(unittest.IsolatedAsyncioTestCase):
    async def test_source_delete_cascades_evidence_and_cited_run_and_upload_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "uploads"
            owned = root / "upload-1"
            owned.mkdir(parents=True)
            (owned / "resume.pdf").write_bytes(b"pdf")
            db = database_with(
                sources=MemoryCollection([{
                    "_id": "source-1", "job_id": "job-1", "path": str(owned),
                    "origin_kind": "chatbot_upload", "total": 1,
                }]),
                jobs=MemoryCollection([{"_id": "job-1", "source_id": "source-1", "status": "completed"}]),
                files=MemoryCollection([{"_id": "file-1", "source_id": "source-1"}]),
                pages=MemoryCollection([
                    {"_id": "page-1", "source_id": "source-1", "file_id": "file-1"},
                    {"_id": "legacy-page", "file_id": "file-1"},
                ]),
                agent_runs=MemoryCollection([{
                    "_id": "run-1", "status": "completed",
                    "request": {"source_ids": ["source-1"]},
                }]),
            )

            self.assertTrue(await delete_source_data(
                "source-1", database=db, upload_root=root,
                remote_source_root=Path(temp) / "remote",
            ))

            self.assertFalse(owned.exists())
            self.assertEqual(db.sources.records, {})
            self.assertEqual(db.jobs.records, {})
            self.assertEqual(db.files.records, {})
            self.assertEqual(db.pages.records, {})
            self.assertEqual(db.agent_runs.records, {})

    async def test_selected_local_folder_records_are_deleted_but_original_files_remain(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "user-documents"
            folder.mkdir()
            original = folder / "chat.txt"
            original.write_text("hello", encoding="utf-8")
            db = database_with(
                sources=MemoryCollection([{
                    "_id": "source-2", "job_id": "job-2", "path": str(folder),
                    "origin_kind": "user_selected_folder",
                }]),
                jobs=MemoryCollection([{"_id": "job-2", "source_id": "source-2", "status": "completed"}]),
                files=MemoryCollection([{"_id": "file-2", "source_id": "source-2"}]),
                pages=MemoryCollection([{"_id": "page-2", "source_id": "source-2"}]),
            )

            await delete_source_data(
                "source-2", database=db, upload_root=Path(temp) / "uploads",
                remote_source_root=Path(temp) / "remote",
            )

            self.assertTrue(original.exists())
            self.assertEqual(db.pages.records, {})
            self.assertEqual(db.files.records, {})

    async def test_active_run_blocks_source_deletion(self):
        db = database_with(
            sources=MemoryCollection([{"_id": "source-3", "job_id": "job-3", "path": "/tmp/x"}]),
            jobs=MemoryCollection([{"_id": "job-3", "source_id": "source-3", "status": "completed"}]),
            agent_runs=MemoryCollection([{
                "_id": "run-3", "status": "running", "request": {"source_ids": ["source-3"]},
            }]),
        )

        with self.assertRaisesRegex(CleanupConflict, "active"):
            await delete_source_data("source-3", database=db)
        self.assertIn("source-3", db.sources.records)
        self.assertIn("run-3", db.agent_runs.records)

    async def test_run_delete_removes_its_generated_source_but_not_selected_folder(self):
        with tempfile.TemporaryDirectory() as temp:
            remote_root = Path(temp) / "remote"
            generated = remote_root / "run-4" / "submitted-link"
            generated.mkdir(parents=True)
            (generated / "page.pdf").write_bytes(b"pdf")
            run_assets = Path(temp) / "uploads" / "agent-runs" / "run-4"
            run_assets.mkdir(parents=True)
            (run_assets / "web-page-1.png").write_bytes(b"png")
            user_folder = Path(temp) / "user-documents"
            user_folder.mkdir()
            original = user_folder / "resume.pdf"
            original.write_bytes(b"pdf")
            db = database_with(
                agent_runs=MemoryCollection([{"_id": "run-4", "status": "completed"}]),
                sources=MemoryCollection([
                    {"_id": "generated", "agent_run_id": "run-4", "path": str(generated),
                     "origin_kind": "submitted_url", "job_id": "job-g"},
                    {"_id": "selected", "agent_run_id": "run-4", "path": str(user_folder),
                     "origin_kind": "user_selected_folder", "job_id": "job-s"},
                ]),
                jobs=MemoryCollection([
                    {"_id": "job-g", "source_id": "generated", "status": "completed"},
                    {"_id": "job-s", "source_id": "selected", "status": "completed"},
                ]),
            )

            self.assertTrue(await delete_agent_run_data(
                "run-4", database=db, upload_root=Path(temp) / "uploads",
                remote_source_root=remote_root,
            ))

            self.assertFalse(generated.exists())
            self.assertFalse(run_assets.exists())
            self.assertTrue(original.exists())
            self.assertEqual(db.agent_runs.records, {})
            self.assertEqual(db.sources.records, {})


if __name__ == "__main__":
    unittest.main()
