"""CLI: evaluate the bundled RAG dataset and print the metric scores."""

from __future__ import annotations

import sys

from .dataset import load_records
from .harness import run_eval
from .models import get_embeddings, get_judge_llm


def main() -> None:
    records = load_records()
    print(f"Evaluating {len(records)} RAG samples with local models (this calls the judge LLM)…\n", file=sys.stderr)

    result = run_eval(records, get_judge_llm(), get_embeddings())

    print("Overall scores (0–1, higher is better):")
    for metric, score in result["overall"].items():
        print(f"  {metric:<20} {score}")

    print("\nPer sample:")
    for row in result["per_sample"]:
        scores = "  ".join(f"{k}={v:.2f}" for k, v in row.items() if k != "question")
        print(f"  - {row['question'][:50]:<52} {scores}")


if __name__ == "__main__":
    main()
