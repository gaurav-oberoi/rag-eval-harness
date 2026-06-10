"""Runs RAGAS metrics over an evaluation dataset and summarises the scores.

Metrics used:
* **faithfulness** — is every claim in the answer supported by the retrieved
  context? (catches hallucinations)
* **answer relevancy** — does the answer actually address the question?
* **context precision** — were the retrieved chunks relevant to the reference?
"""

from __future__ import annotations

from ragas import evaluate
from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, ResponseRelevancy

from .dataset import to_eval_dataset

# name -> metric instance
METRICS = {
    "faithfulness": Faithfulness(),
    "answer_relevancy": ResponseRelevancy(),
    "context_precision": LLMContextPrecisionWithReference(),
}


def aggregate(per_sample: list[dict]) -> dict:
    """Mean of each metric across samples, ignoring missing/NaN values.

    Pure function (no RAGAS), so it's unit-tested directly.
    """
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for row in per_sample:
        for metric, value in row.items():
            if value is None or (isinstance(value, float) and value != value):  # skip None / NaN
                continue
            totals[metric] = totals.get(metric, 0.0) + float(value)
            counts[metric] = counts.get(metric, 0) + 1
    return {m: round(totals[m] / counts[m], 4) for m in totals if counts[m]}


def run_eval(records: list[dict], llm, embeddings, metric_names: list[str] | None = None) -> dict:
    names = metric_names or list(METRICS)
    metrics = [METRICS[n] for n in names]

    result = evaluate(
        dataset=to_eval_dataset(records),
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        show_progress=False,
    )

    df = result.to_pandas()
    # RAGAS names its result columns after each metric's `.name`, which differs
    # from our friendly keys (e.g. context_precision ->
    # llm_context_precision_with_reference). Map them back.
    columns = {name: METRICS[name].name for name in names}
    per_sample = []
    for _, row in df.iterrows():
        per_sample.append({friendly: row[col] for friendly, col in columns.items() if col in row})

    return {
        "overall": aggregate(per_sample),
        "per_sample": [
            {"question": records[i]["user_input"], **per_sample[i]}
            for i in range(len(per_sample))
        ],
    }
