# Evaluation

How the pipeline's output is scored against hand-corrected text, and the
results so far. Design decisions live in the [README](../README.md)
(decision 25 for the metric). Day-to-day status lives in the local
`review.md`.

## How to run

```bash
uv run ocr-pipeline eval out/package.md data/gold/
```

It reads the note, its removal record (`out/package.removed.json`) and every
`spread_NNN.md` in the gold directory, and prints one row per spread plus a
pooled total. A broken gold or labels file is an error, not a score; labels
that match nothing in the note are printed as warnings.

The LLM evaluator has its own command:

```bash
uv run ocr-pipeline llm-eval out/package.md --provider deepseek
```

It sends the removed lines to a model in batches, with real body lines mixed
in as decoys, puts every reply through the gate, and scores the verdicts
against the decoys and the gold labels. The report goes to
`data/work/llm_runs/` (local only).

## Method

**Gold text** (`data/gold/spread_NNN.md`, local only because the book is
copyrighted): the text the final note *should* contain for one spread,
corrected by hand against the scan.

- Every misread is fixed, including in proper names and the book's terms
  (`autopoietic`, not the OCR's `autopoictic`). A typo that is really in the
  print stays (`intial`, spread 41).
- Leftover noise is deleted, and any wrongly removed line is put back.
- Plain text only: no markup or layout, which would put a floor under CER.
- A blank line at each real paragraph break.
- Words hyphenated at a line end are joined (`frequently`); real compounds
  keep their hyphen. A hyphen at the very end of a spread stays, because the
  word continues on the next spread.

**Labels** (`spread_NNN.labels.json`): whole lines only.

- `missed_noise`: noise lines still in the note that the filter should have
  removed, copied exactly from the note. Junk *inside* a text line isn't a
  label: the gold leaves it out, so CER counts it.
- `wrongly_removed`: lines from the removal record that were real text.
- `blocks` (optional): a role note per block (`figure`, `poem`, `toc`, …),
  anchored by its first and last words. It's checked but not scored yet.

**Metrics** (`metrics.py`, `evaluate.py`):

- Before comparing, whitespace is collapsed. Case and punctuation count.
- **CER** = character edit distance (Levenshtein) ÷ gold length in
  characters. **WER** = the same over words. An output much longer than the
  gold can score over 100%.
- **Removal precision** = removed lines that really were noise ÷ all removed
  lines. **Recall** = noise lines removed ÷ (removed noise + missed noise).
- **Pooled totals** add up the edits and lengths across spreads, so each
  spread weighs by its length rather than averaging the rates.

**Not measured yet:** layout and structure. Blocks will be scored by role and
per field (a TOC entry's label, level and page) rather than by CER; CER stays
for prose. See the open design questions in the README.

## Sample

Three spreads of *Autopoiesis and Cognition* (Maturana & Varela, 1980),
85 spreads in total:

| Spread | Why it's in the sample | Words in the gold |
| ------ | ---------------------- | ------------ |
| 5 | A figure with garble, a caption, headings and a Spanish poem | 404 |
| 16 | A dedication and a table of contents | 164 |
| 41 | Clean prose: the best case | 908 |

## Results

The note is the 2026-10-15 run of the whole book (tesseract `eng`, 300 DPI,
`--psm 6`, spreads split into halves, noise-filtered). Each new row is added
on top and is never edited, so the table shows the history.

### 2026-11-18: LLM evaluator

Does a model agree with the noise filter's removals? `deepseek-chat`, JSON
mode, temperature 0; the 245 removed lines in 13 batches of 20, with 3 decoys
each (seed 0), 5 requests at once, 120 s per attempt.

| Measure | Result |
| ------- | ------ |
| Batches accepted by the gate | 13 of 13 (none rejected, no retries needed) |
| Removed lines judged `noise` | 243 of 245 |
| Removed lines judged `review` | 2: `A. N. AUTHOR ‘` (spread 15) and `Biology` (spread 17) |
| Removed lines judged `restore` | 0 |
| Decoys restored | 39 of 39 |
| Agreement with the gold labels | 16 of 16 |

What it says:

- **The model confirms every removal.** The two `review` lines are a byline
  and a running head, so the filter was right there too. This matches the
  harness: removal precision 100%.
- **It catches real text when it is there:** every decoy came back
  `restore`, with a reason.
- **It doesn't address the filter's weak side.** Recall is 47.1%: the misses
  are lines the filter *kept*, and this evaluator only sees removed lines.
  The next input is the kept lines with a low OCR score.

**Limits:** one book, one model, one run. The decoys are easy (long, clearly
prose lines), so 39 of 39 shows the setup works, not how the model does on
hard cases. Only 16 of the removed lines have gold labels, all of them noise.

### 2026-10-28: baseline

| Spread | CER | WER | Removed | Wrongly removed | Missed noise | Precision | Recall |
| ------ | --- | --- | ------- | --------------- | ------------ | --------- | ------ |
| 5 | 9.4% | 21.8% | 14 | 0 | 15 | 100% | 48.3% |
| 16 | 8.5% | 22.6% | 1 | 0 | 2 | 100% | 33.3% |
| 41 | 0.9% | 3.2% | 1 | 0 | 1 | 100% | 50.0% |
| **Pooled** | **3.8%** | **10.4%** | 16 | 0 | 18 | **100%** | **47.1%** |

What it says:

- **Clean prose is nearly right** (spread 41: under 1% of characters). The
  errors are concentrated in figures, the TOC and non-English text.
- **The filter never removed real text in the sample, but it misses more than
  half of the noise lines.** The misses are figure garble (15 of 18), junk at
  the page edge, and one running head with a stray `|` in front, none of
  which the text rules recognise. That's the case
  for position-based roles (architecture gap 4), not for more text rules.
- **The remaining word errors cluster:** the missed garble lines, TOC numerals
  and page numbers (`1$` for `15`), and the Spanish poem read with `eng`
  only.

**Limits:** three spreads from one book, corrected by one person. The numbers
show where the errors are and catch regressions; they don't estimate the
error rate for other books.
