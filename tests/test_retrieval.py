"""Tests for PakLaw RAG retrieval + answering.

These tests load the real FAISS index (built by scripts/ingest.py),
so run ``python scripts/ingest.py`` first. They are intentionally
small: a full eval lives in scripts/eval.py.
"""

import pytest

from src.paklaw.qa import answer_question
from src.paklaw.retrieval import Retriever


@pytest.fixture(scope="module")
def retriever():
    return Retriever()


def test_retrieval_finds_state_religion(retriever):
    results = retriever.search("What is the State religion of Pakistan?", k=5)
    assert results, "no results returned"
    assert any(r["article"] == "2" for r in results)
    assert all(0.0 <= r["score"] <= 1.0 for r in results)


def test_retrieval_scores_ranked(retriever):
    results = retriever.search("freedom of speech and press", k=5)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert any(r["article"] == "19" for r in results)


def test_ask_returns_citations(retriever):
    result = answer_question("How long is the President's term of office?", retriever)
    assert "44" in result["citations"]
    assert result["answer"]
    assert result["retrieval_ms"] > 0


def test_ask_weak_query_reports_it(retriever):
    result = answer_question("zxqv blorp unrelated gibberish", retriever)
    assert result["mode"] == "no-retrieval" or result["citations"] == [] or "could not find" in result["answer"].lower()
