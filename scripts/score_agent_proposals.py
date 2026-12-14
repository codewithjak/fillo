"""Score OCR and proposal outputs against the offline Fillo golden cases.

Input is a JSON array of objects with ``case_id``, ``extracted_text``, and a
serialized ``proposal`` containing a ``fields`` array. No network or model call
is made by this script.
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any


def _normalize(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def score_case(expected: dict[str, Any], actual: dict[str, Any]) -> dict[str, Any]:
    """Return extraction and proposal metrics for one labeled case."""
    extracted_text = _normalize(actual.get("extracted_text", ""))
    required_text = expected.get("required_text", [])
    extracted_hits = [phrase for phrase in required_text if _normalize(phrase) in extracted_text]

    predicted_fields = {
        item.get("field_id"): item
        for item in (actual.get("proposal") or {}).get("fields", [])
        if item.get("field_id")
    }
    expected_fields = expected.get("expected_fields", [])
    status_correct = 0
    matched_expected = 0
    value_correct = 0
    evidence_expected = 0
    evidence_correct = 0
    field_results = []

    for target in expected_fields:
        field_id = target["field_id"]
        predicted = predicted_fields.get(field_id, {})
        status_ok = predicted.get("status") == target["status"]
        status_correct += int(status_ok)
        value_ok = None
        evidence_ok = None
        if target["status"] == "matched":
            matched_expected += 1
            value_ok = _normalize(predicted.get("value")) == _normalize(target.get("value"))
            value_correct += int(value_ok)
            evidence_expected += 1
            excerpts = [
                _normalize(item.get("excerpt"))
                for item in predicted.get("evidence", [])
                if isinstance(item, dict)
            ]
            required_excerpts = [_normalize(item) for item in target.get("evidence", [])]
            evidence_ok = bool(required_excerpts) and all(
                any(required in excerpt for excerpt in excerpts)
                for required in required_excerpts
            )
            evidence_correct += int(evidence_ok)
        field_results.append({
            "field_id": field_id,
            "status_correct": status_ok,
            "value_correct": value_ok,
            "evidence_correct": evidence_ok,
        })

    expected_ids = {item["field_id"] for item in expected_fields}
    unexpected = sorted(set(predicted_fields) - expected_ids)
    return {
        "case_id": expected["case_id"],
        "extraction": {
            "required_phrases": len(required_text),
            "found_phrases": len(extracted_hits),
            "recall": _ratio(len(extracted_hits), len(required_text)),
            "missing_phrases": [phrase for phrase in required_text if phrase not in extracted_hits],
        },
        "proposal": {
            "expected_fields": len(expected_fields),
            "status_accuracy": _ratio(status_correct, len(expected_fields)),
            "matched_value_accuracy": _ratio(value_correct, matched_expected),
            "evidence_accuracy": _ratio(evidence_correct, evidence_expected),
            "unexpected_fields": unexpected,
            "field_results": field_results,
        },
    }


def score_dataset(golden: dict[str, Any], actual_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Score all available cases and aggregate macro-level metrics."""
    actual_by_id = {item["case_id"]: item for item in actual_rows}
    expected_cases = golden.get("cases", [])
    results = [
        score_case(case, actual_by_id.get(case["case_id"], {}))
        for case in expected_cases
    ]
    extraction_values = [item["extraction"]["recall"] for item in results]
    status_values = [item["proposal"]["status_accuracy"] for item in results]
    value_values = [item["proposal"]["matched_value_accuracy"] for item in results]
    evidence_values = [item["proposal"]["evidence_accuracy"] for item in results]
    return {
        "cases_scored": len(results),
        "macro_metrics": {
            "extraction_phrase_recall": _mean(extraction_values),
            "field_status_accuracy": _mean(status_values),
            "matched_value_accuracy": _mean(value_values),
            "evidence_accuracy": _mean(evidence_values),
        },
        "results": results,
    }


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 1.0


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 1.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actual", type=Path, help="JSON array of OCR/proposal outputs")
    parser.add_argument(
        "--golden", type=Path,
        default=Path(__file__).resolve().parents[1] / "evals" / "golden_cases.json",
    )
    args = parser.parse_args()
    golden = json.loads(args.golden.read_text(encoding="utf-8"))
    actual = json.loads(args.actual.read_text(encoding="utf-8"))
    print(json.dumps(score_dataset(golden, actual), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
