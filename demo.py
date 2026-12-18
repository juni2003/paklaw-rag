"""PakLaw RAG — Streamlit demo.

Run:  streamlit run demo.py
Ask a question about the Constitution of Pakistan and see the answer,
its article citations, the retrieved passages and their scores.
"""

import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.paklaw.qa import answer_question  # noqa: E402
from src.paklaw.retrieval import Retriever  # noqa: E402


@st.cache_resource
def get_retriever():
    return Retriever()


st.set_page_config(page_title="PakLaw RAG", page_icon="⚖️")
st.title("⚖️ PakLaw RAG")
st.write(
    "Ask a question about the **Constitution of Pakistan, 1973**. "
    "Answers are grounded in the retrieved articles and cite them — "
    "nothing is answered from outside the text."
)

EXAMPLES = [
    "What is the State religion of Pakistan?",
    "How long is the term of office of the President?",
    "What is the minimum age to be elected to the National Assembly?",
    "Within how many hours must an arrested person be produced before a magistrate?",
    "What majority is needed to amend the Constitution?",
]

question = st.text_input("Your question", value=EXAMPLES[0])
cols = st.columns(len(EXAMPLES))
for col, ex in zip(cols, EXAMPLES):
    if col.button(ex[:28] + "…", key=ex):
        question = ex

if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Retrieving passages…"):
        result = answer_question(question, get_retriever())
    st.subheader("Answer")
    st.write(result["answer"])
    st.caption(
        f"Mode: `{result['mode']}` · retrieval {result['retrieval_ms']} ms · "
        f"generation {result['generation_ms']} ms · "
        f"citations: {', '.join('Article ' + c for c in result['citations']) or 'none'}"
    )
    st.subheader("Retrieved passages")
    for c in result["chunks"]:
        with st.expander(f"Article {c['article']} — {c['title']} (score {c['score']:.3f})"):
            st.write(c["text"])
            st.caption(c["source_url"])

st.divider()
st.caption(
    "Corpus: Constitution of Pakistan, 1973 (308 articles) via pakistani.org. "
    "Not legal advice. Set GROQ_API_KEY for generated answers; without it, "
    "answers are verbatim passages. "
    "Built by Junaid Mohi Ud Din — https://junaid-portfolio-ruby.vercel.app/"
)
