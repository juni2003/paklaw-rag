# PakLaw RAG ⚖️

**Retrieval-augmented question answering over the Constitution of Pakistan, 1973 — with a measured eval harness.**

Ask a question in plain English, get an answer grounded in the actual text of the Constitution, with the article numbers cited. If the retrieved passages don't contain the answer, the system says so instead of guessing.

Built by [Junaid Mohi Ud Din](https://junaid-portfolio-ruby.vercel.app/) · [GitHub](https://github.com/juni2003)

## Why this exists

Most "RAG demos" are a PDF chatbot with no measurement. This one is built the way production RAG is built:

- a **real corpus** (the full Constitution, 308 articles, 51k words — not a toy sample),
- **dense retrieval** (sentence-transformers + FAISS, not keyword search),
- **grounded generation** with a strict "answer only from the context" prompt,
- an **honest extractive fallback** when no LLM key is configured,
- and a **25-question eval harness** that reports real retrieval and answer numbers.

## Architecture

```
Question
   │
   ▼
┌──────────────┐   all-MiniLM-L6-v2 (384-d, CPU)   ┌─────────────┐
│  FastAPI /   │ ───────────────────────────────▶  │ FAISS       │
│  Streamlit   │   cosine similarity, top-k=5      │ IndexFlatIP │
└──────────────┘                                   └──────┬──────┘
   │                                                      │ chunks
   ▼                                                      ▼
┌──────────────┐   Groq Llama-3.3-70B (free tier)  ┌─────────────┐
│  Answer +    │ ◀── grounded prompt, citations ──  │ 308 articles│
│  citations   │   or extractive fallback (no key)  │ 51k words   │
└──────────────┘                                   └─────────────┘
```

Pipeline: **ingest** (`scripts/ingest.py`) chunks each article on clause boundaries (~600 chars, 120 overlap) → embeds with `all-MiniLM-L6-v2` → builds a FAISS `IndexFlatIP` over L2-normalised vectors → **/ask** retrieves top-5, then either generates with Groq or quotes the passages verbatim.

## Eval results

Measured with `python scripts/eval.py` on 25 hand-written questions, each tied to one gold article (see `scripts/eval_questions.json`). Run on CPU, 2026-12-09, extractive-fallback mode (no `GROQ_API_KEY` set):

| Metric | Result |
|---|---|
| Retrieval hit-rate@5 | **96.0%** (24/25) |
| Answer correctness (keyword proxy) | **96.0%** (24/25) |
| Mean retrieval latency | **926.6 ms** |
| Mean total latency | **926.7 ms** |
| Cost per question | $0.00 (local embeddings; Groq free tier when enabled) |

The single miss is an honest near-miss, not a silent failure: for *"Can any law be enacted that is repugnant to the Injunctions of Islam?"* the gold article (227) ranked **6th** (score 0.645), crowded out by four near-duplicate chunks from Article 203D. Hit-rate@10 is 100%. Fixing this properly means de-duplicating retrieved chunks per article (or MMR re-ranking) — listed under Next steps.

**How "answer correctness" is measured:** an answer counts as correct only if it cites the gold article **and** contains at least one gold keyword from the question's ground truth. That is a reproducible proxy, not a human judgement — the full per-question breakdown is in `eval_results.json` after a run. Known limits: keyword matching can miss a correct paraphrase and can pass a wrong answer that happens to contain a keyword. A Groq-based LLM judge is a planned next step.

## Quickstart

```bash
git clone https://github.com/juni2003/paklaw-rag.git
cd paklaw-rag
python -m venv .venv && source .venv/bin/activate
# CPU-only torch first (otherwise pip downloads the ~2 GB CUDA build)
pip install "torch==2.5.1+cpu" --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
pip install -r requirements.txt

# 1. Build the search index (downloads the ~90 MB embedding model once)
python scripts/ingest.py

# 2. Ask from the command line / API
uvicorn app.main:app --reload
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "How long is the President’s term of office?"}'

# 3. Or use the demo UI
streamlit run demo.py

# 4. Run the eval
python scripts/eval.py

# 5. Run the tests
pytest
```

**Optional — generated answers:** set `GROQ_API_KEY` (free tier at
console.groq.com) to get short generated answers grounded in the
retrieved passages. Without it, answers are verbatim quoted passages —
by design, never hallucinated.

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Status, index size, generation mode |
| `POST /ask` | `{"question": "...", "top_k": 5}` → answer, citations, chunks, timings |
| `POST /ingest` | Rebuild the FAISS index from `data/constitution.json` |

## Corpus & sources

Full sourcing, coverage and caveats: [`SOURCES.md`](SOURCES.md).
The corpus (`data/constitution.json`) is the Constitution of Pakistan,
1973 as published at pakistani.org — 308 articles. Seven article
numbers (71, 96, 134, 135, 184, 186, 247) are omitted/repealed in the
source itself and are absent here too; nothing was invented to fill them.

## Limitations

- **One document only.** The Constitution answers constitutional questions; it cannot answer questions about other laws (PPC, CrPC, etc.).
- **Snapshot corpus.** The text is current as of December 2026; later amendments need a re-scrape (`python scripts/scrape.py` + `python scripts/ingest.py`).
- **Extractive fallback is verbose.** Without a Groq key you get quoted passages, not a one-line answer.
- **Not legal advice.** This is a retrieval demo, not a lawyer.

## Next steps

- [ ] Per-article de-duplication / MMR re-ranking in retrieval (fixes the Art 227 rank-6 near-miss)
- [ ] Add PPC / CrPC / Evidence Act corpora
- [ ] Groq-based LLM judge in the eval harness (alongside the keyword proxy)
- [ ] Urdu / Roman-Urdu questions (translate → retrieve → answer)
- [ ] Deploy the API + Streamlit demo (Render free tier)
- [ ] Hybrid retrieval (BM25 + dense) and a reranker


## Example

**Question:** "Within how many hours must an arrested person be produced before a magistrate?"

The system retrieves the most relevant constitutional passages, cites
**Article 10**, and answers from that text (24 hours) instead of
guessing. Every answer includes the article numbers it is grounded in,
the retrieved chunks, and timing information, so a reader can verify the
answer against the source.

## Project structure

```text
paklaw-rag/
├── app/
│   └── main.py              # FastAPI app: /health, /ask, /ingest
├── src/paklaw/
│   ├── corpus.py            # Corpus loading
│   ├── chunking.py          # Article chunking on clause boundaries
│   ├── retrieval.py         # Embeddings + FAISS search
│   └── qa.py                # Grounded answering / extractive fallback
├── scripts/
│   ├── scrape.py            # Rebuild the Constitution corpus
│   ├── ingest.py            # Chunk, embed, build the FAISS index
│   ├── eval.py              # 25-question evaluation harness
│   └── eval_questions.json  # Gold questions and articles
├── tests/                   # API, chunking and retrieval tests
├── data/
│   └── constitution.json    # 308 articles, the source corpus
├── demo.py                  # Streamlit demo UI
├── eval_results.json        # Measured per-question eval output
├── SOURCES.md               # Corpus sourcing and caveats
└── requirements.txt
```

Generated files (`data/index.faiss`, `data/chunks.json`) are git-ignored
and rebuilt locally by `python scripts/ingest.py`.

## Design decisions

- **Measure, don't claim.** Retrieval quality is reported from a
  25-question gold set with known article numbers, including the one
  miss, instead of a hand-picked demo question.
- **No silent hallucination.** Without an LLM key the system quotes the
  retrieved passages verbatim. With a Groq key, generation is restricted
  to the retrieved context and must cite articles.
- **CPU-first and free to run.** `all-MiniLM-L6-v2` embeddings and FAISS
  run locally; there is no paid API required and the measured cost per
  question in fallback mode is $0.
- **Verbatim corpus.** Chunks are checked against the source text, and
  repealed/omitted articles are left absent rather than invented.
- **Small, readable stack.** FastAPI for the API, Streamlit for the demo,
  pytest for tests — each part can be read and changed independently.

## What this demonstrates

- End-to-end RAG engineering: corpus building, chunking, embedding,
  vector search, grounded generation, API, demo UI and tests.
- Evaluation discipline: hit-rate@k, answer-correctness proxy, latency
  and cost measured and published with limitations.
- Honest failure analysis: the Article 227 near-miss is documented with
  its cause and the planned fix (per-article de-duplication / MMR).

## License

MIT — see [LICENSE](LICENSE).
