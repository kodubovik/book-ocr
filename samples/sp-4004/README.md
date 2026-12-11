# Sample book: NASA SP-4004

Three scanned pages of *Astronautics and Aeronautics, 1963: Chronology on
Science, Technology, and Policy* (NASA Historical Staff, 1964; NASA SP-4004),
a US government work in the public domain.

| File | What it is |
| ---- | ---------- |
| `pages.pdf` | book pages 187 (right-hand), 364 (month opening) and 444 (left-hand), 300 DPI scans, in that order |
| `book.toml` | the book config: metadata, the gold folder, and this book's running heads |
| `gold/` | hand-corrected text (`spread_NNN.md`) and noise labels (`spread_NNN.labels.json`) for each page |

Run it from the repository root:

```sh
mkdir -p out
uv run ocr-pipeline run --book samples/sp-4004/book.toml out/sample data/work/
uv run ocr-pipeline eval out/sample.md --book samples/sp-4004/book.toml
```

Expected (tesseract 5, `eng`): CER 0.7%, WER 2.7%, noise recall and precision
100% (3 of 3 running heads removed, no real line). Other tesseract versions
may differ slightly in CER and WER.
