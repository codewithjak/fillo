import unittest

from app.agent.intake import _verify_destination_proposals, _verify_proposal_citations
from app.agent.schemas import (
    EvidenceCitationDraft,
    FieldProposalDraft,
    FormInspection,
    FormLocator,
    InspectedFormField,
    IntakeProposalDraft,
)


class EvidenceValidationTests(unittest.TestCase):
    def setUp(self):
        self.registry = {
            "doc:1": {
                "source_type": "document_page",
                "source_name": "resume.pdf",
                "page": 2,
                "method": "pdf_text",
                "confidence": None,
                "text": "Name: Ada Lovelace. Email: ada@example.com",
            }
        }

    def test_matched_value_requires_an_exact_read_excerpt_and_carries_provenance(self):
        proposal = _verify_proposal_citations(
            IntakeProposalDraft(fields=[FieldProposalDraft(
                field_name="Name",
                status="matched",
                value="Ada Lovelace",
                evidence=[EvidenceCitationDraft(
                    evidence_id="doc:1", role="value", excerpt="Ada Lovelace"
                )],
            )]),
            self.registry,
        )

        field = proposal.fields[0]
        self.assertEqual(field.status, "matched")
        self.assertEqual(field.value, "Ada Lovelace")
        self.assertEqual(field.evidence[0].source_name, "resume.pdf")
        self.assertEqual(field.evidence[0].page, 2)

    def test_invented_excerpt_or_value_is_rejected(self):
        proposal = _verify_proposal_citations(
            IntakeProposalDraft(fields=[FieldProposalDraft(
                field_name="Name",
                status="matched",
                value="Grace Hopper",
                evidence=[EvidenceCitationDraft(
                    evidence_id="doc:1", role="value", excerpt="Grace Hopper"
                )],
            )]),
            self.registry,
        )

        self.assertEqual(proposal.fields[0].status, "no_match")
        self.assertTrue(proposal.fields[0].validation_errors)
        self.assertEqual(proposal.fields[0].value, None)

    def test_destination_values_cannot_use_screenshot_text_as_source_evidence(self):
        field = InspectedFormField(
            field_id="name", label="Name", tag="input", type="text",
            locators=[FormLocator(strategy="id", value="name", unique=True)],
        )
        registry = {
            "web:1": {
                "source_type": "web_screenshot",
                "source_name": "application.png",
                "page": 1,
                "text": "Name: Ada Lovelace",
            }
        }
        proposal = _verify_destination_proposals(
            draft=IntakeProposalDraft(fields=[FieldProposalDraft(
                field_id="name",
                field_name="Name",
                status="matched",
                value="Ada Lovelace",
                evidence=[EvidenceCitationDraft(
                    evidence_id="web:1", role="value", excerpt="Ada Lovelace"
                )],
            )]),
            evidence_registry=registry,
            destination_fields=[field],
            inspection_status="completed",
        )

        self.assertEqual(proposal.fields[0].status, "no_match")
        self.assertTrue(any("source document pages" in error for error in proposal.fields[0].validation_errors))

    def test_ambiguous_candidates_must_each_be_evidenced(self):
        proposal = _verify_proposal_citations(
            IntakeProposalDraft(fields=[FieldProposalDraft(
                field_name="Employer",
                status="ambiguous",
                candidate_values=["Ada Systems", "Grace Labs"],
                evidence=[EvidenceCitationDraft(
                    evidence_id="doc:1", role="value", excerpt="Ada Systems"
                )],
            )]),
            self.registry,
        )

        self.assertEqual(proposal.fields[0].status, "no_match")
        self.assertTrue(any("candidate" in error for error in proposal.fields[0].validation_errors))

    def test_web_page_evidence_retains_a_retrievable_screenshot_reference(self):
        proposal = _verify_proposal_citations(
            IntakeProposalDraft(fields=[FieldProposalDraft(
                field_name="Invoice total",
                status="matched",
                value="$125.00",
                evidence=[EvidenceCitationDraft(
                    evidence_id="web:1", role="value", excerpt="Total Due: $125.00"
                )],
            )]),
            {"web:1": {
                "source_type": "web_screenshot",
                "source_name": "receipt.example",
                "page": 2,
                "method": "ocr",
                "confidence": 0.9,
                "screenshot_url": "/api/v1/agent/runs/abc/evidence/screenshots/2",
                "text": "Total Due: $125.00",
            }},
        )

        self.assertEqual(
            proposal.fields[0].evidence[0].screenshot_url,
            "/api/v1/agent/runs/abc/evidence/screenshots/2",
        )


if __name__ == "__main__":
    unittest.main()
