"""Dense retrieval with sentence-transformers + FAISS.

Embeddings: ``all-MiniLM-L6-v2`` (384-dim, runs on CPU, no GPU needed).
Index: FAISS ``IndexFlatIP`` over L2-normalised embeddings, i.e. cosine
similarity. The index and the chunk list are persisted to disk by
``scripts/ingest.py`` and re-loaded by the API at startup.

The embedding model is loaded lazily (first use) so that ``--help``,
tests that do not need embeddings, and module imports stay fast.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_INDEX = Path(__file__).resolve().parents[2] / "data" / "index.faiss"
DEFAULT_CHUNKS = Path(__file__).resolve().parents[2] / "data" / "chunks.json"

_model = None


def get_model():
    """Load (once) and return the sentence-transformers model."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Embed texts and L2-normalise them for cosine similarity."""
    model = get_model()
    embeddings = model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(embeddings, dtype=np.float32)


class Retriever:
    """FAISS-backed retriever over pre-built chunks."""

    def __init__(self, index_path: str | Path = DEFAULT_INDEX,
                 chunks_path: str | Path = DEFAULT_CHUNKS):
        import faiss

        self.faiss = faiss
        self.index = faiss.read_index(str(index_path))
        with open(chunks_path, encoding="utf-8") as f:
            self.chunks = [dict(c) for c in json.load(f)]
        if self.index.ntotal != len(self.chunks):
            raise ValueError(
                f"index has {self.index.ntotal} vectors but "
                f"{len(self.chunks)} chunks on disk"
            )

    @classmethod
    def build(cls, chunks: list[dict], index_path: str | Path = DEFAULT_INDEX,
              chunks_path: str | Path = DEFAULT_CHUNKS) -> "Retriever":
        """Embed chunks, build the FAISS index and persist both."""
        import faiss

        texts = [c["text"] for c in chunks]
        t0 = time.time()
        embeddings = embed_texts(texts)
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        faiss.write_index(index, str(index_path))
        with open(chunks_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=1)
        elapsed = time.time() - t0
        print(f"indexed {len(chunks)} chunks in {elapsed:.1f}s "
              f"(dim={embeddings.shape[1]})")
        return cls(index_path, chunks_path)

    def search(self, query: str, k: int = 5) -> list[dict]:
        """Return the top-k chunks for a query, each with a score."""
        query_vec = embed_texts([query])
        scores, indices = self.index.search(query_vec, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            chunk = dict(self.chunks[idx])
            chunk["score"] = float(score)
            results.append(chunk)
        return results
