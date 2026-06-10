"""Wraps local Ollama models in the RAGAS adapters.

RAGAS metrics are themselves LLM-judged, so they need a judge model and an
embedding model. Both are local Ollama here — the whole evaluation runs offline
with no API key.
"""

from __future__ import annotations

import os

from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper


def get_judge_llm() -> LangchainLLMWrapper:
    return LangchainLLMWrapper(
        ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=0,
        )
    )


def get_embeddings() -> LangchainEmbeddingsWrapper:
    return LangchainEmbeddingsWrapper(
        OllamaEmbeddings(
            model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    )
