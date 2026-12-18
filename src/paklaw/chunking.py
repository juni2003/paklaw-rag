"""Chunking.

Each constitutional article becomes one or more overlapping chunks so
that retrieval can return the precise clause instead of a whole (often
very long) article. Chunks are cut on clause boundaries ``(1)``,
``(2)`` ... where possible, then on sentence boundaries, and only as a
last resort mid-sentence. Every chunk keeps its article number, title
and source URL so answers can cite them.

Chunks quote the source text verbatim: chunk text is always a slice of
the original article text (never re-joined fragments), and overlap
seams are cut at word boundaries.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

CHUNK_CHARS = 600
OVERLAP_CHARS = 120

CLAUSE_RE = re.compile(r"\(\d+[A-Za-z]?\)")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    text: str
    article: str
    title: str
    source_url: str
    chunk_index: int

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "article": self.article,
            "title": self.title,
            "source_url": self.source_url,
            "chunk_index": self.chunk_index,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(
            text=d["text"],
            article=d["article"],
            title=d["title"],
            source_url=d["source_url"],
            chunk_index=d["chunk_index"],
        )


def _trim_leading_partial_word(text: str) -> str:
    """Drop a leading partial word (from a mid-word cut) up to the first space."""
    cut = text.find(" ")
    if 0 <= cut < len(text) - 1:
        return text[cut + 1:]
    return text


def _unit_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) spans of the article's clause units.

    A unit runs from its clause marker to the next marker (or the end
    of the article). Text before the first marker is its own unit.
    Falls back to sentence spans when there are no clause markers.
    """
    markers = list(CLAUSE_RE.finditer(text))
    if not markers:
        spans: list[tuple[int, int]] = []
        start = 0
        for m in SENTENCE_RE.finditer(text):
            spans.append((start, m.end()))
            start = m.end()
        if start < len(text):
            spans.append((start, len(text)))
        return [(s, e) for s, e in spans if text[s:e].strip()]
    spans = []
    if markers[0].start() > 0:
        spans.append((0, markers[0].start()))
    for i, m in enumerate(markers):
        end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
        spans.append((m.start(), end))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def _hard_split_span(text: str, start: int, end: int,
                     chunk_chars: int, overlap_chars: int) -> list[tuple[int, int]]:
    """Split one over-long span into <=chunk_chars windows with overlap."""
    out: list[tuple[int, int]] = []
    s = start
    while end - s > chunk_chars:
        cut = s + chunk_chars
        out.append((s, cut))
        # next window restarts overlap_chars before the cut, at a word boundary
        nxt = cut - overlap_chars
        space = text.find(" ", nxt, cut)
        s = space + 1 if space != -1 else nxt
    out.append((s, end))
    return out


def chunk_article(article: dict, chunk_chars: int = CHUNK_CHARS,
                  overlap_chars: int = OVERLAP_CHARS) -> list[Chunk]:
    """Chunk one article dict into overlapping chunks.

    Chunk text is always a verbatim slice of the article text.
    """
    text = article["text"]
    units = _unit_spans(text)
    # fold punctuation-only spans (e.g. a lone "]") into the previous
    # span so they never become a chunk of their own
    folded: list[tuple[int, int]] = []
    for s, e in units:
        if folded and len(text[s:e].strip()) < 3 and all(
            ch in "[](){}.,;:" for ch in text[s:e].strip()
        ):
            ps, _ = folded[-1]
            folded[-1] = (ps, e)
        else:
            folded.append((s, e))
    units = folded
    # a leading punctuation-only span (e.g. an article starting "[")
    # folds into the following span instead
    while (
        len(units) > 1
        and len(text[units[0][0]:units[0][1]].strip()) < 3
        and all(ch in "[](){}.,;:" for ch in text[units[0][0]:units[0][1]].strip())
    ):
        units[1] = (units[0][0], units[1][1])
        units.pop(0)
    # hard-split over-long units first
    spans: list[tuple[int, int]] = []
    for s, e in units:
        if e - s > chunk_chars:
            spans.extend(_hard_split_span(text, s, e, chunk_chars, overlap_chars))
        else:
            spans.append((s, e))
    # greedy-pack units into chunks; overlap by carrying the tail units
    chunks: list[Chunk] = []
    i = 0
    while i < len(spans):
        j = i
        while j < len(spans) and spans[j][1] - spans[i][0] <= chunk_chars:
            j += 1
        if j == i:  # single span longer than budget (should not happen)
            j = i + 1
        chunks.append((spans[i][0], spans[j - 1][1]))
        if j >= len(spans):
            break
        # Next chunk restarts at the first unit that straddles the
        # overlap boundary (~overlap_chars before this chunk's end),
        # so consecutive chunks overlap by about overlap_chars.
        tail_start = spans[j - 1][1] - overlap_chars
        nxt = j
        for k in range(i, j):
            if spans[k][1] > tail_start:
                nxt = k
                break
        i = nxt if nxt > i else j
    return [
        Chunk(
            text=text[s:e].strip(),
            article=article["article"],
            title=article.get("title", ""),
            source_url=article.get("source_url", ""),
            chunk_index=n,
        )
        for n, (s, e) in enumerate(chunks)
    ]


def chunk_corpus(articles: list[dict], **kwargs) -> list[Chunk]:
    """Chunk every article in the corpus."""
    out: list[Chunk] = []
    for article in articles:
        out.extend(chunk_article(article, **kwargs))
    return out
