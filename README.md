# rag-eval-harness

Don't just build RAG — **measure** it. This harness scores a RAG system's outputs with
[RAGAS](https://docs.ragas.io) metrics — **faithfulness**, **answer relevancy**, and **context
precision** — so you can catch hallucinations and bad retrieval objectively instead of eyeballing
answers. The judge model and embeddings are local [Ollama](https://ollama.com); no API key.

![ragas](https://img.shields.io/badge/RAGAS-evaluation-1c3c3c) ![local](https://img.shields.io/badge/judge-local%20%2F%20Ollama-38bdf8)

```
$ python -m app.cli
Overall scores (0–1, higher is better):
  faithfulness         0.75
  answer_relevancy     0.80
  context_precision    1.00

Per sample:
  - How much does the Nimbus Pro plan cost?    faithfulness=1.00  ...
  - Does Nimbus offer phone support?           faithfulness=0.00  ...   ← hallucination caught
```

The bundled dataset deliberately includes a **hallucinated answer** (it claims Nimbus has phone
support when the context says it doesn't) — and faithfulness drops it to **0.00**, exactly what an
eval harness is for.

## The metrics

| Metric | Question it answers | Needs |
|--------|---------------------|-------|
| **faithfulness** | Is every claim in the answer supported by the retrieved context? | judge LLM |
| **answer_relevancy** | Does the answer actually address the question? | judge LLM + embeddings |
| **context_precision** | Were the retrieved chunks relevant to the reference? | judge LLM |

Each evaluation record is a RAG interaction — `user_input`, `response`, `retrieved_contexts`,
`reference` ([`app/data/eval_dataset.json`](app/data/eval_dataset.json)). RAGAS metrics are
themselves LLM-judged, so the harness wraps a local model as the judge
([`app/models.py`](app/models.py)).

## How the AI works (no paid dependency)

Judge LLM = `ChatOllama` (default **qwen2.5:7b**); embeddings = `nomic-embed-text` — wrapped in
RAGAS's LangChain adapters. Everything runs locally.

## Run

```bash
ollama pull qwen2.5:7b && ollama pull nomic-embed-text && ollama serve
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m app.cli                  # evaluate the bundled dataset
uvicorn app.main:app --reload      # API: POST /api/evaluate (bundled or your own samples)
```

```bash
curl -s localhost:8000/api/evaluate -H 'content-type: application/json' \
  -d '{"metrics":["faithfulness"]}'
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The 7 tests cover dataset loading/validation, `EvaluationDataset` construction, the metric registry,
and the pure score **aggregation** (means, NaN handling) — all offline. The metric computations
themselves run against a local judge model in the live run.

## Docker

```bash
docker build -t rag-eval-harness .
docker run --rm -p 8000:8000 --network host \
  -e OLLAMA_BASE_URL=http://localhost:11434 rag-eval-harness
```

## License

MIT
