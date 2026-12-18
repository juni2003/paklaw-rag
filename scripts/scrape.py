"""Reproduce the corpus scrape.

Fetches the Constitution of Pakistan, 1973 from pakistani.org
(34 part/chapter pages), splits it into articles, strips the
amendment footnote section, and writes data/constitution.json.

Usage:
    python scripts/scrape.py [--out data/constitution.json]
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import urllib.request
from pathlib import Path

BASE = "https://www.pakistani.org/pakistan/constitution/"
HDR = {"User-Agent": "Mozilla/5.0 (research; PakLaw RAG corpus build)"}
ART_RE = re.compile(r"<nobr><b>(\d+[A-Z]?)\.?</b></nobr>")
SUP_RE = re.compile(r"<sup>.*?</sup>", re.S)


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers=HDR)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode("utf-8", errors="ignore")


def clean(s: str) -> str:
    s = SUP_RE.sub("", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    s = re.sub(r"[ \t\r]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n", s)
    return s.strip()


def scrape() -> list[dict]:
    index = fetch(BASE)
    pages = sorted(
        set(re.findall(r'href="/pakistan/constitution/((?:part|annex)[^"]*\.html)"', index))
    )
    articles, seen = [], set()
    for p in pages:
        raw = fetch(BASE + p).split("<h3>Notes</h3>")[0]
        parts = ART_RE.split(raw)
        for i in range(1, len(parts), 2):
            num, seg = parts[i], parts[i + 1] if i + 1 < len(parts) else ""
            tm = re.search(r"<b>(.*?)</b>", seg, re.S)
            title = re.sub(r"\s+", " ", clean(tm.group(1))).strip() if tm else ""
            body = re.sub(r"\s+", " ", clean(seg[tm.end():] if tm else seg)).strip()
            if num in seen or len(body) < 20:
                continue
            seen.add(num)
            articles.append(
                {"article": num, "title": title, "text": body,
                 "source_url": BASE + p}
            )
    articles.sort(key=lambda a: (int(re.match(r"\d+", a["article"]).group()), a["article"]))
    return articles


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/constitution.json")
    args = parser.parse_args()
    articles = scrape()
    print(f"articles parsed: {len(articles)}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(articles, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
