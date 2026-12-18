"""Eval harness for PakLaw RAG.

Usage:
    python scripts/eval.py [--top-k 5] [--out eval_results.json]

Measures, for each of the 25 hand-written questions in
``eval_questions.json`` (each tied to one gold article):

- **Retrieval hit-rate@k**: fraction of questions where the gold
  article appears in the top-k retrieved chunks.
- **Answer correctness** (keyword proxy): fraction of answers that
  contain at least one of the question's gold keywords AND cite the
  gold article. This is a transparent, reproducible proxy — not a human
  judgement. In generative mode the answer text is judged; in
  extractive mode the quoted passages are judged. The rubric and its
  limits are stated in the README.
- **Latency**: mean retrieval ms and mean total ms per question.
- **Cost**: $0.00 — local embeddings + (optional) Groq free tier.

Results are printed as a table and written to ``eval_results.json``.
Exit code is 0 even if scores are low — the numbers are the point,
not a pass/fail gate.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paklaw.qa import answer_question  # noqa: E402
from src.paklaw.retrieval import Retriever  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load_questions() -> list[dict]:
    with open(ROOT / "scripts" / "eval_questions.json", encoding="utf-8") as f:
        return json.load(f)


def judge_answer(answer: str, citations: list[str], q: dict) -> bool:
    """Keyword-proxy correctness: gold article cited AND a gold keyword present."""
    text = answer.lower()
    keyword_hit = any(kw.lower() in text for kw in q["keywords"])
    return q["gold_article"] in citations and keyword_hit


def run(top_k: int = 5) -> dict:
    retriever = Retriever()
    questions = load_questions()
    rows = []
    retrieval_times, total_times = [], []
    hits = correct = 0

    for q in questions:
        t0 = time.time()
        result = answer_question(q["question"], retriever, top_k=top_k)
        total_ms = (time.time() - t0) * 1000
        retrieval_times.append(result["retrieval_ms"])
        total_times.append(total_ms)

        retrieved_articles = {c["article"] for c in result["chunks"]}
        hit = q["gold_article"] in retrieved_articles
        ok = judge_answer(result["answer"], result["citations"], q)
        hits += int(hit)
        correct += int(ok)
        rows.append({
            "question": q["question"],
            "gold_article": q["gold_article"],
            "retrieved_articles": sorted(retrieved_articles),
            "hit": hit,
            "correct": ok,
            "mode": result["mode"],
            "total_ms": round(total_ms, 1),
        })
        print(f"[{'HIT ' if hit else 'miss'}|{'OK ' if ok else 'bad'}] "
              f"Art {q['gold_article']}: {q['question'][:70]}")

    n = len(questions)
    summary = {
        "n_questions": n,
        "top_k": top_k,
        "hit_rate_at_k": round(hits / n, 3),
        "answer_correctness_keyword_proxy": round(correct / n, 3),
        "mean_retrieval_ms": round(sum(retrieval_times) / n, 1),
        "mean_total_ms": round(sum(total_times) / n, 1),
        "mode": rows[0]["mode"] if rows else "unknown",
        "cost_usd": 0.0,
        "rows": rows,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out", default="eval_results.json")
    args = parser.parse_args()

    summary = run(top_k=args.top_k)
    print("\n================ EVAL RESULTS ================")
    print(f"questions:            {summary['n_questions']}")
    print(f"retrieval hit-rate@{args.top_k}: {summary['hit_rate_at_k']:.1%}")
    print(f"answer correctness:   {summary['answer_correctness_keyword_proxy']:.1%} "
          "(keyword proxy, see README)")
    print(f"mean retrieval time:  {summary['mean_retrieval_ms']} ms")
    print(f"mean total time:      {summary['mean_total_ms']} ms")
    print(f"mode:                 {summary['mode']}")
    print(f"cost:                 ${summary['cost_usd']:.2f}")
    print("==============================================")

    out_path = ROOT / args.out
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
