# Sources

## Corpus — the Constitution of Pakistan, 1973

The corpus is the full text of the **Constitution of Pakistan, 1973**,
scraped from the public text hosted at:

- https://www.pakistani.org/pakistan/constitution/
  (34 part/chapter pages, e.g. `part2.ch1.html`, `part7.ch2.html`)

The Constitution is a public document of the Government of Pakistan.
The text on pakistani.org reproduces it with amendment history notes;
the amendment footnotes were stripped during scraping, and the bracketed
`[...]` substitutions (e.g. `[Majlis-e-Shoora (Parliament)]`) are kept
as they appear in the source, because they are the current wording.

**What was scraped, and how (reproducible):** `scripts/scrape.py` in
the project history fetched each part page, split it on the article
number markers (`<nobr><b>19</b></nobr>`), took the bold heading as the
article title, stripped the amendment footnote section (`<h3>Notes</h3>`
onwards) and footnote superscripts, and wrote `data/constitution.json`.

**Coverage:** 308 articles (308 of 308 articles present in the source).
Article numbers 71, 96, 134, 135, 184, 186 and 247 have **no entry**
because they are omitted/repealed in the source text itself — e.g.
Article 71 is absent from the source page (the page jumps from
Article 70 to Article 72). Nothing was invented to fill those gaps.

**Size:** 302,457 characters / 51,344 words across 308 articles.

## What this is NOT

- Not legal advice. This is a retrieval demo over one public document.
- Not an official source. For authoritative text, use the National
  Assembly / Ministry of Law and Justice publications.
- The corpus is a snapshot (December 2026). Later amendments are not
  reflected until the corpus is re-scraped.
