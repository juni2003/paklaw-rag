"""Build the FAISS search index from the Constitution corpus.

Usage:
    python scripts/ingest.py

Writes data/index.faiss and data/chunks.json. Downloads the
all-MiniLM-L6-v2 embedding model (~90 MB) on first run.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paklaw.chunking import chunk_corpus  # noqa: E402
from src.paklaw.corpus import corpus_stats, load_corpus  # noqa: E402
from src.paklaw.retrieval import Retriever  # noqa: E402


def main() -> None:
    articles = load_corpus()
    print(f"corpus: {corpus_stats(articles)}")
    chunks = chunk_corpus(articles)
    print(f"chunks: {len(chunks)}")
    Retriever.build([c.to_dict() for c in chunks])
    print("done. Start the API with: uvicorn app.main:app --reload")


if __name__ == "__main__":
    main()
