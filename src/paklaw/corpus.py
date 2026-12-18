"""Corpus loading.

The corpus is the full text of the Constitution of Pakistan, 1973 as
published at https://www.pakistani.org/pakistan/constitution/ (see
SOURCES.md). ``data/constitution.json`` is a list of articles::

    {"article": "19", "title": "Freedom of speech, etc.",
     "text": "Every citizen shall have ...",
     "source_url": "https://www.pakistani.org/.../part2.ch1.html"}

Article numbers 71, 96, 134, 135, 184, 186 and 247 are absent because
they are omitted/repealed in the source text itself.
"""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_CORPUS = Path(__file__).resolve().parents[2] / "data" / "constitution.json"


def load_corpus(path: str | Path = DEFAULT_CORPUS) -> list[dict]:
    """Load the constitution articles from JSON."""
    with open(path, encoding="utf-8") as f:
        articles = json.load(f)
    if not articles:
        raise ValueError(f"empty corpus at {path}")
    return articles


def corpus_stats(articles: list[dict]) -> dict:
    return {
        "articles": len(articles),
        "characters": sum(len(a["text"]) for a in articles),
        "words": sum(len(a["text"].split()) for a in articles),
    }
