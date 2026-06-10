"""Offline tests: dataset loading/validation, EvaluationDataset construction, and
the pure score aggregation. The RAGAS metrics themselves need a judge LLM and are
exercised by the live run, not here."""

import json

import pytest

from app.dataset import load_records, to_eval_dataset
from app.harness import METRICS, aggregate


def test_loads_bundled_dataset():
    records = load_records()
    assert len(records) >= 3
    for r in records:
        assert {"user_input", "response", "retrieved_contexts", "reference"} <= r.keys()


def test_validation_rejects_missing_fields(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"user_input": "q", "response": "a"}]))
    with pytest.raises(ValueError, match="missing fields"):
        load_records(bad)


def test_validation_rejects_empty(tmp_path):
    empty = tmp_path / "empty.json"
    empty.write_text("[]")
    with pytest.raises(ValueError, match="non-empty"):
        load_records(empty)


def test_to_eval_dataset_builds_samples():
    records = load_records()
    dataset = to_eval_dataset(records)
    assert len(dataset.samples) == len(records)
    assert dataset.samples[0].user_input == records[0]["user_input"]


def test_metric_registry_has_expected_metrics():
    assert set(METRICS) == {"faithfulness", "answer_relevancy", "context_precision"}


def test_aggregate_means_and_skips_nan():
    per_sample = [
        {"faithfulness": 1.0, "answer_relevancy": 0.8},
        {"faithfulness": 0.0, "answer_relevancy": float("nan")},  # NaN ignored
    ]
    result = aggregate(per_sample)
    assert result["faithfulness"] == 0.5
    assert result["answer_relevancy"] == 0.8  # only the valid value counted


def test_aggregate_handles_empty():
    assert aggregate([]) == {}
