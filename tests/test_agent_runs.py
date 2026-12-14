import copy
import unittest

from app.agent.runs import (
    enqueue_agent_run, execute_agent_run, get_agent_run, list_agent_runs,
    make_run_record, resume_agent_run,
)
from app.agent.schemas import GoalPlan, IntakeProposal
from app.schema.index import AgentIntakeInput


class MemoryRuns:
    """Small async collection fake for run lifecycle unit tests."""

    def __init__(self):
        self.records = {}

    @staticmethod
    def _matches(record, query):
        for key, expected in query.items():
            actual = record
            for part in key.split("."):
                actual = actual.get(part) if isinstance(actual, dict) else None
            if isinstance(expected, dict) and "$in" in expected:
                if actual not in expected["$in"]:
                    return False
            elif actual != expected:
                return False
        return True

    async def find_one(self, query):
        for record in self.records.values():
            if self._matches(record, query):
                return copy.deepcopy(record)
        return None

    def find(self, query, projection=None):
        return MemoryRunCursor(list(self.records.values()))

    async def insert_one(self, record):
        self.records[record["_id"]] = copy.deepcopy(record)

    async def find_one_and_update(self, query, update, return_document=None):
        for key, record in self.records.items():
            if self._matches(record, query):
                self._apply(record, update)
                return copy.deepcopy(record)
        return None

    async def update_one(self, query, update):
        for record in self.records.values():
            if self._matches(record, query):
                before = copy.deepcopy(record)
                self._apply(record, update)
                return type("UpdateResult", (), {"modified_count": int(before != record)})()
        return type("UpdateResult", (), {"modified_count": 0})()

    @staticmethod
    def _apply(record, update):
        record.update(copy.deepcopy(update.get("$set", {})))
        for key, value in update.get("$push", {}).items():
            record.setdefault(key, []).append(copy.deepcopy(value))
        for key in update.get("$unset", {}):
            record.pop(key, None)


class MemoryRunCursor:
    def __init__(self, rows):
        self.rows = copy.deepcopy(rows)

    def sort(self, key, direction):
        self.rows.sort(key=lambda item: item.get(key), reverse=direction < 0)
        return self

    def limit(self, amount):
        self.rows = self.rows[:amount]
        return self

    async def to_list(self, length=None):
        return self.rows[:length] if length is not None else self.rows


class AgentRunLifecycleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.collection = MemoryRuns()
        self.request = AgentIntakeInput(
            url="https://example.test/form",
            goal="Fill this form using the selected documents",
            source_path=None,
            idempotency_key="chat-turn-17",
        )

    async def test_enqueue_is_persisted_and_idempotent(self):
        scheduled = []
        first = await enqueue_agent_run(self.request, scheduled.append, collection=self.collection)
        second = await enqueue_agent_run(self.request, scheduled.append, collection=self.collection)

        self.assertEqual(first["_id"], second["_id"])
        self.assertEqual(first["status"], "pending")
        self.assertEqual(scheduled, [first["_id"], first["_id"]])
        self.assertEqual(len(self.collection.records), 1)
        provenance = make_run_record(self.request)["model_provenance"]
        self.assertIn("proposal_evaluator_model", provenance)
        self.assertIn("ocr_engine", provenance)

    async def test_recent_runs_have_chatbot_friendly_summaries(self):
        first = await enqueue_agent_run(self.request, lambda _: None, collection=self.collection)
        listed = await list_agent_runs(collection=self.collection)
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0].run_id, first["_id"])
        self.assertEqual(listed[0].goal, self.request.goal)
        self.assertEqual(listed[0].status, "pending")
        self.assertEqual(listed[0].destination_host, "example.test")

    async def test_idempotency_key_cannot_be_reused_for_other_request(self):
        await enqueue_agent_run(self.request, lambda _: None, collection=self.collection)
        different = self.request.model_copy(update={"goal": "Inspect the page"})

        with self.assertRaisesRegex(ValueError, "different request"):
            await enqueue_agent_run(different, lambda _: None, collection=self.collection)

    async def test_execution_persists_structured_output_and_can_be_polled(self):
        record = await enqueue_agent_run(self.request, lambda _: None, collection=self.collection)

        async def runner(**kwargs):
            kwargs["activity"].append({"tool": "inspect_submitted_link", "status": "completed", "details": {}})
            return (
                GoalPlan(action="fill", target_record="form", expected_result="prepared proposal"),
                "Proposal ready",
                IntakeProposal(status="ready"),
                None,
            )

        await execute_agent_run(record["_id"], lambda *_: None, collection=self.collection, runner=runner)
        result = await get_agent_run(record["_id"], collection=self.collection)

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.goal_plan.action, "fill")
        self.assertEqual(result.proposal.status, "ready")
        self.assertEqual(result.tool_activity[0].tool, "inspect_submitted_link")
        self.assertIsNotNone(result.finished_at)

    async def test_failure_is_saved_and_resume_returns_to_pending(self):
        record = await enqueue_agent_run(self.request, lambda _: None, collection=self.collection)

        async def runner(**kwargs):
            raise RuntimeError("temporary model failure")

        await execute_agent_run(record["_id"], lambda *_: None, collection=self.collection, runner=runner)
        failed = await get_agent_run(record["_id"], collection=self.collection)
        self.assertEqual(failed.status, "failed")
        self.assertIn("temporary model failure", failed.error)

        scheduled = []
        resumed = await resume_agent_run(record["_id"], scheduled.append, collection=self.collection)
        self.assertEqual(resumed["status"], "pending")
        self.assertEqual(scheduled, [record["_id"]])


if __name__ == "__main__":
    unittest.main()
