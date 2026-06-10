"""Loads and validates the evaluation dataset.

Each record is one RAG interaction to score:
  user_input         the question asked
  response           the answer your RAG system produced
  retrieved_contexts the chunks your retriever returned
  reference          the ground-truth answer (for reference-based metrics)
"""

from __future__ import annotations

import json
from pathlib import Path

from ragas import EvaluationDataset, SingleTurnSample

DATA_PATH = Path(__file__).parent / "data" / "eval_dataset.json"

REQUIRED_FIELDS = {"user_input", "response", "retrieved_contexts", "reference"}


def load_records(path: Path = DATA_PATH) -> list[dict]:
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("dataset must be a non-empty JSON array")
    for i, rec in enumerate(records):
        missing = REQUIRED_FIELDS - rec.keys()
        if missing:
            raise ValueError(f"record {i} is missing fields: {sorted(missing)}")
        if not isinstance(rec["retrieved_contexts"], list):
            raise ValueError(f"record {i}: retrieved_contexts must be a list")
    return records


def to_eval_dataset(records: list[dict]) -> EvaluationDataset:
    samples = [
        SingleTurnSample(
            user_input=r["user_input"],
            response=r["response"],
            retrieved_contexts=r["retrieved_contexts"],
            reference=r["reference"],
        )
        for r in records
    ]
    return EvaluationDataset(samples=samples)
