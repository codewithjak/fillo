import unittest

from scripts.score_agent_proposals import score_case, score_dataset


class ProposalEvaluationTests(unittest.TestCase):
    def test_scores_extraction_matching_and_evidence(self):
        expected = {
            "case_id": "sample",
            "required_text": ["Ada Lovelace", "ada@example.test"],
            "expected_fields": [
                {"field_id": "name", "status": "matched", "value": "Ada Lovelace",
                 "evidence": ["Ada Lovelace"]},
                {"field_id": "authorization", "status": "no_match", "value": None,
                 "evidence": []},
            ],
        }
        actual = {
            "case_id": "sample",
            "extracted_text": "ADA LOVELACE\nmissing email",
            "proposal": {"fields": [
                {"field_id": "name", "status": "matched", "value": "ada lovelace",
                 "evidence": [{"excerpt": "Ada Lovelace"}]},
                {"field_id": "authorization", "status": "no_match"},
            ]},
        }

        result = score_case(expected, actual)

        self.assertEqual(result["extraction"]["recall"], 0.5)
        self.assertEqual(result["proposal"]["status_accuracy"], 1.0)
        self.assertEqual(result["proposal"]["matched_value_accuracy"], 1.0)
        self.assertEqual(result["proposal"]["evidence_accuracy"], 1.0)
        self.assertEqual(result["extraction"]["missing_phrases"], ["ada@example.test"])

    def test_missing_run_output_is_scored_as_misses(self):
        golden = {"cases": [{
            "case_id": "missing",
            "required_text": ["invoice 12"],
            "expected_fields": [{
                "field_id": "invoice_number", "status": "matched", "value": "12",
                "evidence": ["invoice 12"],
            }],
        }]}

        result = score_dataset(golden, [])

        self.assertEqual(result["cases_scored"], 1)
        self.assertEqual(result["macro_metrics"]["extraction_phrase_recall"], 0.0)
        self.assertEqual(result["macro_metrics"]["field_status_accuracy"], 0.0)
        self.assertEqual(result["macro_metrics"]["matched_value_accuracy"], 0.0)
        self.assertEqual(result["macro_metrics"]["evidence_accuracy"], 0.0)


if __name__ == "__main__":
    unittest.main()
