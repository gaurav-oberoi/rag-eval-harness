"""FastAPI service that scores a RAG dataset with RAGAS metrics."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .dataset import load_records
from .harness import METRICS, run_eval
from .models import get_embeddings, get_judge_llm

state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["llm"] = get_judge_llm()
    state["embeddings"] = get_embeddings()
    yield
    state.clear()


app = FastAPI(title="rag-eval-harness", version="1.0.0", lifespan=lifespan)


class Sample(BaseModel):
    user_input: str
    response: str
    retrieved_contexts: list[str]
    reference: str


class EvalRequest(BaseModel):
    samples: list[Sample] | None = Field(None, description="omit to use the bundled dataset")
    metrics: list[str] | None = None


@app.post("/api/evaluate")
def evaluate_endpoint(req: EvalRequest) -> dict:
    if req.metrics:
        unknown = set(req.metrics) - set(METRICS)
        if unknown:
            raise HTTPException(400, f"unknown metrics: {sorted(unknown)}. available: {sorted(METRICS)}")
    records = [s.model_dump() for s in req.samples] if req.samples else load_records()
    return run_eval(records, state["llm"], state["embeddings"], req.metrics)


@app.get("/api/metrics")
def list_metrics() -> dict:
    return {"metrics": sorted(METRICS)}


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}
