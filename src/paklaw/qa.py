"""Answering.

Two modes:

1. **Generative** (when ``GROQ_API_KEY`` is set): the retrieved chunks
   are passed to a Groq-hosted Llama-3 model with a strict system prompt
   — answer ONLY from the provided context, cite the article number of
   every claim, and say plainly when the context does not contain the
   answer. Groq's free tier makes this effectively $0.
2. **Extractive fallback** (no API key): the answer is the retrieved
   passages themselves, quoted verbatim with their article citations.
   Nothing is paraphrased and nothing is invented, so the answer can
   never hallucinate law that is not in the Constitution.

In both modes, if the best retrieval score is below ``MIN_SCORE`` the
system says so instead of answering — a weak retrieval is reported,
not papered over.
"""

from __future__ import annotations

import os
import time

MIN_SCORE = 0.25
DEFAULT_TOP_K = 5
GROQ_MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = (
    "You answer questions about the Constitution of Pakistan, 1973, "
    "using ONLY the context passages given below. Rules:\n"
    "1. Base every claim on a passage in the context. Do not use outside knowledge.\n"
    "2. Cite the article number for every factual claim, e.g. (Article 19).\n"
    "3. If the context does not contain the answer, say exactly: "
    "\"I could not find this in the Constitution passages retrieved.\" "
    "Do not guess.\n"
    "4. Keep the answer short — two to four sentences — then stop.\n"
    "5. Quote the most relevant sentence verbatim when it directly answers the question."
)


def _groq_answer(question: str, chunks: list[dict]) -> str:
    from groq import Groq

    context = "\n\n".join(
        f"[Article {c['article']} — {c['title']}]\n{c['text']}"
        for c in chunks
    )
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ],
        temperature=0.0,
        max_tokens=400,
    )
    return completion.choices[0].message.content.strip()


def _extractive_answer(question: str, chunks: list[dict]) -> str:
    lines = [
        "No generative model is configured, so here is the most relevant "
        "passage from the Constitution itself (quoted verbatim):",
        "",
    ]
    for c in chunks[:2]:
        lines.append(f"Article {c['article']} — {c['title']}: \"{c['text']}\"")
        lines.append("")
    lines.append(
        "Set the GROQ_API_KEY environment variable to get a short "
        "generated answer grounded in these passages instead."
    )
    return "\n".join(lines).strip()


def answer_question(question: str, retriever, top_k: int = DEFAULT_TOP_K,
                    min_score: float = MIN_SCORE) -> dict:
    """Answer one question. Returns answer, citations, chunks, timing."""
    t0 = time.time()
    chunks = retriever.search(question, k=top_k)
    retrieval_ms = (time.time() - t0) * 1000

    if not chunks or chunks[0]["score"] < min_score:
        return {
            "question": question,
            "answer": (
                "I could not find a relevant passage in the Constitution "
                "for this question (best retrieval score "
                f"{chunks[0]['score']:.2f} is below the {min_score} threshold)."
            ),
            "citations": [],
            "chunks": chunks,
            "mode": "no-retrieval",
            "retrieval_ms": round(retrieval_ms, 1),
            "generation_ms": 0.0,
        }

    t1 = time.time()
    if os.environ.get("GROQ_API_KEY"):
        answer = _groq_answer(question, chunks)
        mode = "generative-groq"
    else:
        answer = _extractive_answer(question, chunks)
        mode = "extractive-fallback"
    generation_ms = (time.time() - t1) * 1000

    citations = sorted({c["article"] for c in chunks})
    return {
        "question": question,
        "answer": answer,
        "citations": citations,
        "chunks": chunks,
        "mode": mode,
        "retrieval_ms": round(retrieval_ms, 1),
        "generation_ms": round(generation_ms, 1),
    }
