# Evaluation

How well the pipeline does on real scans, and how that is measured.

## What is measured

Each book has a few **gold pages**: the text the final note should contain
for that page, corrected by hand against the scan, plus **labels** for the
noise lines (running heads, page numbers, garble) the filter should remove.

| Metric | What it says |
| ------ | ------------ |
| CER / WER | Character / word error rate of the note against the gold text (edit distance over gold length), pooled over the gold pages |
| Removal precision | Of the lines removed on the gold pages, the share that really were noise |
| Removal recall | Of the labelled noise lines, the share that were removed |

```bash
uv run ocr-pipeline eval note.md --book config/my-book.toml   # gold_dir from the book file
uv run ocr-pipeline eval note.md path/to/gold/                # or a gold folder
```

`eval` reads the note, its removal record and every `spread_NNN.md` (gold
text) and `spread_NNN.labels.json` (noise labels) in the gold folder, and
prints one row per page plus a pooled total.

## Gold rules

- Every OCR misread is fixed, including names and technical terms. Typos
  that are really in the print stay.
- Noise is deleted; a real line the filter removed is put back.
- Plain text only: no markup or layout.
- Words hyphenated at a line end are joined; real compounds keep their hyphen.
- Footnotes keep their number at the start; reference marks stay as digits
  after the word.
- Tables: one row per line, cells in reading order separated by single
  spaces; dot leaders and rules between cells are left out.
- Numbers as printed (`8, 327` keeps the book's space).
- Printed bullets are written `•`.
- Small caps are written in full caps (`NASA`): plain text has no small caps.

## Books

| Book | Scan | Gold pages | In the repo |
| ---- | ---- | ---------- | ----------- |
| *Autopoiesis and Cognition* (Maturana & Varela, 1980) | 85 scans, two book pages per scan; prose, a figure, a poem, a table of contents | 3: figure page, table of contents, plain prose | no |
| *History of Military Mobilization in the United States Army, 1775-1945* (Kreidberg & Henry, 1955; US Army, public domain) | 744 scans, one page per scan; footnotes, many tables, chapter titles as running heads | 4, drawn at random, one per page type: table, chapter opening, plain text, footnotes | no |
| *Astronautics and Aeronautics, 1963* (NASA Historical Staff, 1964; NASA SP-4004, public domain) | 618 scans, one page per scan; a dense dated chronology, running head with the year | 3, drawn at random: month opening, right-hand page, left-hand page | yes: [`samples/sp-4004/`](../samples/sp-4004/) |

Only the third book is in the repository: its three gold pages, with their
scans and book config, are the sample in
[`samples/sp-4004/`](../samples/sp-4004/), and running it reproduces that
book's numbers below. The first book is copyrighted; the second is public
domain but not included. Their results are reported but can't be
rerun from the repository.

## Results

tesseract (`eng`, 300 DPI), whole book, scored on the gold pages.

### Noise filter (deterministic rules)

| Book | Setup | CER | WER | Precision | Recall |
| ---- | ----- | --- | --- | --------- | ------ |
| Autopoiesis | default rules + the book's running heads | 3.8% | 10.4% | 100% | 47.1% (16 of 34) |
| Military Mobilization | default rules only | 8.0% | 6.9% | 100% | 50% (2 of 4) |
| Military Mobilization | + the book's 26 running heads, + dot-leader cleanup | **0.8%** | **3.4%** | 100% | **100%** (4 of 4) |
| Astronautics 1963 | default rules only | 1.6% | 3.3% | 100% | 33.3% (1 of 3) |
| Astronautics 1963 | + the book's running heads | **0.7%** | **2.7%** | 100% | **100%** (3 of 3) |

- The default rules carry over to a book they weren't written for: on the
  second book they removed the page-number heads and bare page numbers with
  no real line lost on the gold pages.
- What they can't know is a book's own running heads (chapter titles); a
  list in the book's config file removes them.
- Dot leaders in tables (`Delaware. _.._.----------. 55, 277`) were the
  largest error on the table page (CER 35.4%); cutting them out of kept
  lines brings it to 2.5%. A check of the 1,137 changed lines found no prose.
- On the third book the default page-number rule missed most left-hand heads
  because the head contains the year (`100 ASTRONAUTICS AND AERONAUTICS,
  1963`); the book's config widens that rule's pattern, and every match is a
  page top.
- The third book's PDF came with its own OCR layer (Acrobat Capture 3.0).
  On the same gold pages it reads about three times worse than tesseract:
  WER 9.3% vs 2.7% (CER 2.0% vs 0.7%), running heads left out of both.
- On the first book most of the missed noise is garble from a figure, which
  text rules can't catch without risking real text.

### LLM triage and human review (first book)

`ocr-pipeline audit` sends the kept lines that look suspicious (low OCR
score or few letters) to a model in batches, with known noise lines mixed
in as decoys, and validates every answer against a typed schema. A person
then answers each line the model calls noise (`remove`, `keep` or `fix`);
only `remove` lines are taken out, into separate `*.audited.*` files.

| Measure | Result |
| ------- | ------ |
| Suspicious kept lines sent to the model (DeepSeek, `deepseek-chat`) | 473, in 24 batches; all 24 answers passed validation |
| Judged noise by the model | 68 |
| Kept by the person against the model | 4 of 68 (2 headings and a prose line kept as `fix`, 2 codes kept) |
| Recall on the gold pages | 47.1% → **94.1%** |
| Precision on the gold pages | 100% |
| CER / WER on the gold pages | 3.8% / 10.4% → **1.3% / 5.4%** |
| Tokens | about 89,000 in, 14,000 out for the whole book |

On the gold pages the model caught every noise line it was shown and
called no real line noise. Outside them it called some real text noise,
which is why nothing is removed without a person.

### Rules vs model (first book)

How much comes from the rules, and how much from the model? The book was
OCR'd again with the removal rules off and the same suspicious lines sent
to the model. Recall counts all 34 noise lines on the gold pages,
including those the rules remove.

| Measure | Rules + model | Model only |
| ------- | ------------- | ---------- |
| Recall on the gold pages | **94.1%** (32 of 34) | 82.4% (28 of 34) |
| Real lines on the gold pages judged noise | 0 | 0 |
| Lines judged noise (each one a question for the person) | 68 | 209 |
| Tokens, whole book | about 103,000 | about 115,000 |

- **The model agrees with the rules:** of the 139 rule removals it was
  shown, it judged 137 noise.
- **But 98 of the 237 rule removals never reach it.** Running heads and
  page numbers OCR cleanly, so they don't look suspicious. Five of the six
  lines the model-only run missed on gold are of this kind.
- **They catch different noise.** The rules remove the regular kind (heads,
  page numbers) cheaply and with certainty; the model catches garble that no
  text rule can remove safely. Without the rules, recall drops 12 points and
  the person has three times as many lines to review.

## Limits

- Few gold pages: 3, 4 and 3 per book, with 34, 4 and 3 noise lines. The numbers
  show the direction, not a precise rate.
- The running-head lists were read off each book's own pages, so the
  results show what a book config can do, not how rules do on unseen books.
- Precision outside the gold pages is checked by hand, not measured.
- One OCR engine (tesseract), one model for triage; the LLM triage and
  review have been run on the first book only. On the second book the
  suspicious-line selection picks about a quarter of all lines (table rows,
  and clean lines with one unsure word) and almost none of the noise, so a
  model run there would measure the selection, not the model; reworking
  the selection is the next step.
- No OCR correction yet: misread words in kept lines stay as read.
