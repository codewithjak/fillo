import unittest
from unittest.mock import patch

from app.agent.intake import route_goal_action, run_intake_agent
from app.agent.intake import _propose_from_evidence
from app.agent.schemas import (
    EvidenceCitationDraft, FieldProposalDraft, GoalPlan, IntakeProposalDraft,
)


class PlannerStub:
    def __init__(self, plan):
        self.plan = plan

    def with_structured_output(self, _schema):
        return self

    async def ainvoke(self, _messages):
        return self.plan


class ProposalStub:
    def __init__(self, proposal):
        self.proposal = proposal

    def with_structured_output(self, _schema):
        return self

    async def ainvoke(self, _messages):
        return self.proposal


class GoalRoutingTests(unittest.IsolatedAsyncioTestCase):
    def test_recognized_goal_actions_map_to_distinct_workflows(self):
        self.assertEqual(route_goal_action("fill"), "prepare_destination_proposal")
        self.assertEqual(route_goal_action("create"), "prepare_destination_proposal")
        self.assertEqual(route_goal_action("extract"), "extract_structured_information")
        self.assertEqual(route_goal_action("inspect"), "inspect_only")
        self.assertEqual(route_goal_action("other"), "clarify")
        self.assertEqual(route_goal_action("unexpected"), "clarify")

    async def test_unclassified_goal_stops_before_creating_intake_tools(self):
        planner = PlannerStub(GoalPlan(
            action="other",
            target_record="unclear request",
            expected_result="clarification",
        ))
        with patch("app.agent.intake.get_chat_model", return_value=planner):
            plan, response, proposal, inspection = await run_intake_agent(
                url="https://example.test/",
                goal="Do the thing",
                source_path=None,
                source_ids=[],
                schedule_job=lambda *_: self.fail("No scan should be scheduled"),
                activity=[],
            )

        self.assertEqual(plan.action, "other")
        self.assertIn("Please clarify", response)
        self.assertIsNone(proposal)
        self.assertIsNone(inspection)

    async def test_extract_goal_proposes_cited_information_without_a_destination_form(self):
        model = ProposalStub(IntakeProposalDraft(fields=[FieldProposalDraft(
            field_name="Invoice total",
            status="matched",
            value="$125.00",
            evidence=[EvidenceCitationDraft(
                evidence_id="doc:invoice:1", role="value", excerpt="Total Due: $125.00"
            )],
        )]))
        result = await _propose_from_evidence(
            model=model,
            goal="Extract the total from this receipt",
            goal_plan=GoalPlan(
                action="extract", target_record="receipt", expected_result="total"
            ),
            evidence_registry={"doc:invoice:1": {
                "source_type": "document_page",
                "source_name": "receipt.pdf",
                "page": 1,
                "method": "ocr",
                "confidence": 0.97,
                "text": "Store\nTotal Due: $125.00",
            }},
            form_inspection=None,
        )

        self.assertEqual(result.status, "ready")
        self.assertEqual(result.fields[0].field_name, "Invoice total")
        self.assertEqual(result.fields[0].value, "$125.00")
        self.assertEqual(result.fields[0].evidence[0].source_name, "receipt.pdf")


if __name__ == "__main__":
    unittest.main()
