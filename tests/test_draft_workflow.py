import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from test_agent_runs import MemoryRuns
from app.agent.schemas import (
    FormInspection,
    FormLocator,
    InspectedSubmitControl,
    InspectedFormField,
    IntakeProposal,
    ProposedField,
)
from app.agent.workflow import (
    approve_agent_draft,
    build_draft_result,
    create_agent_draft,
    execute_approved_draft,
)
from app.config import settings
from app.schema.index import AgentDraftRequest, FieldOverride


def make_text_field(*, required=True, field_id="name", label="Name"):
    return InspectedFormField(
        field_id=field_id,
        label=label,
        tag="input",
        type="text",
        required=required,
        locators=[FormLocator(strategy="id", value=field_id, unique=True, control_type="text")],
    )


def make_inspection(fields, *, status="completed", submit_controls=None):
    return FormInspection(
        status=status,
        fields=fields,
        submit_controls=submit_controls or [InspectedSubmitControl(
            field_id="submit-save",
            label="Save",
            form_index=0,
            method="POST",
            action="https://example.test/form",
            locators=[FormLocator(strategy="id", value="save", unique=True)],
        )],
    )


class DraftWorkflowTests(unittest.TestCase):
    def test_supported_model_match_becomes_revisioned_draft(self):
        field = make_text_field()
        result = build_draft_result(
            inspection=make_inspection([field]),
            proposal=IntakeProposal(status="ready", fields=[
                ProposedField(field_id="name", field_name="Name", status="matched", value="Ada Lovelace")
            ]),
            request=AgentDraftRequest(),
            destination="https://example.test/form",
        )

        self.assertEqual(result.status, "ready")
        self.assertEqual(result.fields[0].value, "Ada Lovelace")
        self.assertEqual(result.fields[0].origin, "proposal")
        self.assertEqual(result.submit_action, "https://example.test/form")
        self.assertEqual(result.submit_method, "POST")
        self.assertEqual(len(result.revision), 64)

    def test_user_override_can_resolve_a_missing_required_value(self):
        field = make_text_field()
        result = build_draft_result(
            inspection=make_inspection([field]),
            proposal=IntakeProposal(status="needs_review", fields=[
                ProposedField(field_id="name", field_name="Name", status="no_match")
            ]),
            request=AgentDraftRequest(overrides=[FieldOverride(field_id="name", value="Ada")]),
            destination="https://example.test/form",
        )

        self.assertEqual(result.status, "ready")
        self.assertEqual(result.fields[0].origin, "user")
        self.assertEqual(result.fields[0].value, "Ada")

    def test_invalid_override_and_partial_inspection_require_review(self):
        email_field = InspectedFormField(
            field_id="email", label="Email", tag="input", type="email", required=True,
            locators=[FormLocator(strategy="id", value="email", unique=True)],
        )
        result = build_draft_result(
            inspection=make_inspection([email_field], status="partial"),
            proposal=IntakeProposal(status="no_evidence"),
            request=AgentDraftRequest(overrides=[FieldOverride(field_id="email", value="not-an-email")]),
            destination="https://example.test/form",
        )

        self.assertEqual(result.status, "needs_review")
        self.assertTrue(any("email format" in error for error in result.errors))
        self.assertTrue(any("partial" in error for error in result.errors))

    def test_unknown_override_is_rejected(self):
        result = build_draft_result(
            inspection=make_inspection([make_text_field()]),
            proposal=IntakeProposal(status="ready"),
            request=AgentDraftRequest(overrides=[FieldOverride(field_id="invented", value="x")]),
            destination="https://example.test/form",
        )
        self.assertEqual(result.status, "needs_review")
        self.assertTrue(any("not inspected" in error for error in result.errors))

    def test_blank_required_override_is_rejected(self):
        result = build_draft_result(
            inspection=make_inspection([make_text_field()]),
            proposal=IntakeProposal(status="no_evidence"),
            request=AgentDraftRequest(overrides=[FieldOverride(field_id="name", value="  ")]),
            destination="https://example.test/form",
        )
        self.assertEqual(result.status, "needs_review")
        self.assertTrue(any("required field cannot be blank" in error for error in result.errors))

    def test_multiple_submit_actions_require_an_explicit_choice(self):
        controls = [
            InspectedSubmitControl(
                field_id="submit-save", label="Save draft", form_index=0,
                method="POST", action="https://example.test/form",
                locators=[FormLocator(strategy="id", value="save", unique=True)],
            ),
            InspectedSubmitControl(
                field_id="submit-send", label="Submit", form_index=0,
                method="POST", action="https://example.test/form",
                locators=[FormLocator(strategy="id", value="send", unique=True)],
            ),
        ]
        result = build_draft_result(
            inspection=make_inspection([make_text_field()], submit_controls=controls),
            proposal=IntakeProposal(status="ready", fields=[
                ProposedField(field_id="name", field_name="Name", status="matched", value="Ada")
            ]),
            request=AgentDraftRequest(),
            destination="https://example.test/form",
        )
        self.assertEqual(result.status, "needs_review")
        self.assertTrue(any("Choose which inspected submit button" in error for error in result.errors))

    def test_cross_origin_submission_is_not_marked_ready_for_generic_execution(self):
        inspection = make_inspection([make_text_field()]).model_copy(update={
            "page_url": "https://example.test/form",
            "submit_controls": [InspectedSubmitControl(
                field_id="submit-save", label="Save", form_index=0,
                method="POST", action="https://records.other.test/create",
                locators=[FormLocator(strategy="id", value="save", unique=True)],
            )],
        })
        result = build_draft_result(
            inspection=inspection,
            proposal=IntakeProposal(status="ready", fields=[
                ProposedField(field_id="name", field_name="Name", status="matched", value="Ada")
            ]),
            request=AgentDraftRequest(),
            destination="https://example.test/form",
        )
        self.assertEqual(result.status, "needs_review")
        self.assertTrue(any("another origin" in error for error in result.errors))


class ApprovalExecutionTests(unittest.IsolatedAsyncioTestCase):
    def _approved_run(self):
        return {
            "_id": "run-draft",
            "status": "completed",
            "request": {"url": "https://example.test/form"},
            "form_inspection": FormInspection(status="completed", fields=[]).model_dump(),
            "draft": {"status": "ready", "revision": "rev-1", "fields": []},
            "approved_at": datetime.now(timezone.utc),
            "approved_revision": "rev-1",
            "execution": {"status": "not_started"},
        }

    async def test_approval_is_bound_to_exact_draft_revision(self):
        collection = MemoryRuns()
        record = self._approved_run()
        collection.records[record["_id"]] = record

        approved = await approve_agent_draft(
            record["_id"], "rev-1", True, collection=collection
        )
        self.assertTrue(approved)
        self.assertEqual(collection.records[record["_id"]]["approved_revision"], "rev-1")

        with self.assertRaisesRegex(ValueError, "does not match"):
            await approve_agent_draft(record["_id"], "old-revision", True, collection=collection)

    async def test_approval_cannot_overwrite_a_concurrent_execution_claim(self):
        class ExecutionWinsDuringApproval(MemoryRuns):
            async def update_one(self, query, update):
                self.records["run-draft"]["execution"]["status"] = "executing"
                return await super().update_one(query, update)

        collection = ExecutionWinsDuringApproval()
        record = self._approved_run()
        record["approved_at"] = None
        record["approved_revision"] = None
        collection.records[record["_id"]] = record

        approved = await approve_agent_draft(
            record["_id"], "rev-1", True, collection=collection
        )

        self.assertFalse(approved)
        self.assertEqual(collection.records[record["_id"]]["execution"]["status"], "executing")
        self.assertIsNone(collection.records[record["_id"]].get("approved_revision"))

    async def test_execution_is_single_claim_and_never_retries_submission(self):
        collection = MemoryRuns()
        record = self._approved_run()
        collection.records[record["_id"]] = record
        calls = []

        async def submitter(*_args):
            calls.append("submitted")
            return {"status": "unconfirmed", "confirmation": "Check destination manually"}

        result = await execute_approved_draft(
            record["_id"], collection=collection, submitter=submitter
        )
        self.assertEqual(result.status, "unconfirmed")
        self.assertEqual(calls, ["submitted"])

        with self.assertRaisesRegex(ValueError, "already started"):
            await execute_approved_draft(record["_id"], collection=collection, submitter=submitter)
        self.assertEqual(calls, ["submitted"])

    async def test_execution_requires_approval(self):
        collection = MemoryRuns()
        record = self._approved_run()
        record["approved_at"] = None
        record["approved_revision"] = None
        collection.records[record["_id"]] = record

        with self.assertRaisesRegex(ValueError, "not been explicitly approved"):
            await execute_approved_draft(
                record["_id"], collection=collection, submitter=lambda *_: None
            )


class DraftCreationTests(unittest.IsolatedAsyncioTestCase):
    async def test_replacing_a_draft_removes_the_previous_screenshot(self):
        collection = MemoryRuns()
        field = make_text_field()
        record = {
            "_id": "run-draft-create",
            "status": "completed",
            "request": {"url": "https://example.test/form"},
            "form_inspection": make_inspection([field]).model_dump(),
            "proposal": IntakeProposal(status="ready", fields=[
                ProposedField(field_id="name", field_name="Name", status="matched", value="Ada")
            ]).model_dump(),
            "execution": {"status": "not_started"},
        }
        collection.records[record["_id"]] = record

        async def renderer(_url, _inspection, _fields, screenshot_path):
            screenshot_path.parent.mkdir(parents=True, exist_ok=True)
            screenshot_path.write_bytes(b"draft image")

        with TemporaryDirectory() as temporary, patch.object(settings, "upload_root", Path(temporary)):
            first = await create_agent_draft(
                record["_id"], AgentDraftRequest(), collection=collection, renderer=renderer
            )
            old_path = Path(collection.records[record["_id"]]["draft_screenshot_path"])
            self.assertTrue(old_path.is_file())

            second = await create_agent_draft(
                record["_id"],
                AgentDraftRequest(overrides=[FieldOverride(field_id="name", value="Grace")]),
                collection=collection,
                renderer=renderer,
            )

            new_path = Path(collection.records[record["_id"]]["draft_screenshot_path"])
            self.assertNotEqual(first.revision, second.revision)
            self.assertFalse(old_path.exists())
            self.assertTrue(new_path.is_file())

    async def test_draft_creation_cannot_reset_a_concurrent_execution_claim(self):
        collection = MemoryRuns()
        field = make_text_field()
        record = {
            "_id": "run-draft-race",
            "status": "completed",
            "request": {"url": "https://example.test/form"},
            "form_inspection": make_inspection([field]).model_dump(),
            "proposal": IntakeProposal(status="ready", fields=[
                ProposedField(field_id="name", field_name="Name", status="matched", value="Ada")
            ]).model_dump(),
            "execution": {"status": "not_started"},
        }
        collection.records[record["_id"]] = record

        async def renderer(_url, _inspection, _fields, screenshot_path):
            screenshot_path.parent.mkdir(parents=True, exist_ok=True)
            screenshot_path.write_bytes(b"draft image")
            collection.records[record["_id"]]["execution"]["status"] = "executing"

        with TemporaryDirectory() as temporary, patch.object(settings, "upload_root", Path(temporary)):
            with self.assertRaisesRegex(ValueError, "changed while Fillo was creating"):
                await create_agent_draft(
                    record["_id"], AgentDraftRequest(), collection=collection, renderer=renderer
                )

            persisted = collection.records[record["_id"]]
            self.assertEqual(persisted["execution"]["status"], "executing")
            self.assertNotIn("draft", persisted)
            self.assertEqual(list((Path(temporary) / "drafts").glob("*.png")), [])


if __name__ == "__main__":
    unittest.main()
