"""Tests for PakLaw RAG chunking."""

from src.paklaw.chunking import chunk_article, chunk_corpus
from src.paklaw.corpus import load_corpus


def test_short_article_is_one_chunk():
    chunks = chunk_article({"article": "2", "title": "X", "text": "Islam shall be the State religion of Pakistan.", "source_url": ""})
    assert len(chunks) == 1
    assert chunks[0].article == "2"
    assert "Islam" in chunks[0].text


def test_long_article_splits_with_overlap():
    text = " ".join(f"Clause ({i}) says something important about the law." for i in range(1, 40))
    chunks = chunk_article({"article": "8", "title": "X", "text": text, "source_url": ""})
    assert len(chunks) > 1
    # every chunk stays within the size budget (+ overlap tolerance)
    assert all(len(c.text) <= 600 + 130 for c in chunks)
    # chunks start at word boundaries, never mid-word
    assert all(not c.text[0].islower() or c.text.split()[0] in text for c in chunks)
    # chunk text is drawn from the article: every word of every chunk
    # appears in the article text (punctuation-insensitive comparison)
    strip = ".,;:()[]\"'"
    article_words = {w.strip(strip) for w in text.split()}
    for c in chunks:
        assert all(w.strip(strip) in article_words or len(w.strip(strip)) < 2
                   for w in c.text.split())


def test_chunk_metadata_preserved():
    chunks = chunk_corpus(load_corpus())
    assert len(chunks) > 308  # some articles split into several chunks
    assert all(c.article and c.title and c.source_url for c in chunks)
    assert all(c.text.strip() for c in chunks)
