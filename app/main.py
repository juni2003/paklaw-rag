"""PakLaw RAG API — FastAPI service.

Endpoints:
    GET  /health  — status + index size + generation mode
    POST /ask     — {"question": "...", "top_k": 5} -> answer + citations
    POST /ingest  — rebuild the FAISS index from data/constitution.json

Run:  uvicorn app.main:app --reload
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.paklaw.chunking import chunk_corpus
from src.paklaw.corpus import load_corpus
from src.paklaw.qa import answer_question
from src.paklaw.retrieval import DEFAULT_CHUNKS, DEFAULT_INDEX, Retriever

app = FastAPI(
    title="PakLaw RAG",
    description=(
        "Retrieval-augmented question answering over the Constitution "
        "of Pakistan, 1973."
    ),
    version="0.1.0",
)

_retriever: Retriever | None = None


def get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        if not Path(DEFAULT_INDEX).exists():
            raise HTTPException(
                status_code=503,
                detail="Search index not built yet. Run: python scripts/ingest.py",
            )
        _retriever = Retriever()
    return _retriever


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[str]
    chunks: list[dict]
    mode: str
    retrieval_ms: float
    generation_ms: float


@app.get("/health")
def health() -> dict:
    index_exists = Path(DEFAULT_INDEX).exists()
    n_chunks = 0
    if index_exists:
        try:
            n_chunks = len(get_retriever().chunks)
        except Exception:
            pass
    return {
        "status": "ok",
        "index_built": index_exists,
        "chunks": n_chunks,
        "mode": "generative-groq" if os.environ.get("GROQ_API_KEY")
                else "extractive-fallback",
    }


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    result = answer_question(req.question, get_retriever(), top_k=req.top_k)
    return AskResponse(**result)


@app.post("/ingest")
def ingest() -> dict:
    """Rebuild the FAISS index from the corpus (takes a few minutes)."""
    global _retriever
    articles = load_corpus()
    chunks = chunk_corpus(articles)
    _retriever = Retriever.build(
        [c.to_dict() for c in chunks],
        index_path=DEFAULT_INDEX,
        chunks_path=DEFAULT_CHUNKS,
    )
    return {"status": "ok", "articles": len(articles), "chunks": len(chunks)}
