# Offline extraction and matching evaluations

`golden_cases.json` contains small synthetic examples for three target uses:
mapping a resume to a job application, a receipt to an ERP expense form, and a
chat transcript to a sales record. They are smoke-test fixtures, not a
representative production benchmark.

Capture one JSON row per run in this shape, keeping the same `case_id`:

```json
[
  {
    "case_id": "receipt_erp_record",
    "extracted_text": "Northstar Office Supply\nInvoice 8042\nTotal: $128.40",
    "proposal": {
      "fields": [
        {
          "field_id": "vendor",
          "status": "matched",
          "value": "Northstar Office Supply",
          "evidence": [{"excerpt": "Northstar Office Supply"}]
        }
      ]
    }
  }
]
```

Run the scorer with:

```sh
PYTHONPATH=src .venv/bin/python scripts/score_agent_proposals.py actual-runs.json
```

It reports OCR required-phrase recall, field-status accuracy, matched-value
accuracy, and evidence accuracy by case and as macro averages. Add de-identified
and consented representative examples before using these metrics to compare
providers or make release decisions. The scorer makes no network or model calls.
