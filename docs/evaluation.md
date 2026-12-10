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

With `--kept` it judges the suspicious lines the filter kept instead (README
decision 36), with removed lines hidden among them as decoys, and scores the
gold spreads' missed noise:

```bash
uv run ocr-pipeline llm-eval out/package.md --provider deepseek --kept
```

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
- Footnotes (added 2026-12-09, second book): the footnote number stays at
  the start of its note, as printed (`30 Memo for WPD. …`); a reference mark
  in the text stays as digits after the word (`service.32`).
- Tables (added 2026-12-09): one row per line, cells in reading order
  separated by single spaces; the title, the column heads (one line) and the
  source line are text. Dot leaders and rules between cells are not.
- Numbers as printed (added 2026-12-09): `8, 327` keeps the book's space
  after the thousands comma; reformatting is a later step, not gold.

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
`--psm 6`, spreads split into halves, noise-filtered), re-run on 2026-11-26
with the same text to add `lines.json`. Each new row is added on top and is
never edited, so the table shows the history.

### 2026-12-07: human review of the kept-line verdicts (M3-3)

Does a person on every removal keep the M3-1 recall while stopping the real
text loss outside gold? `ocr-pipeline audit --from-run` replays the
2026-11-26 verdicts (no model call), and a person answers each real line the
model judged `noise` or `review` (decoys never asked): `remove`, `keep` or
`fix` (real text with OCR damage, kept and listed). Only `remove` lines are
taken out, into `package.audited.*`; the input files stay unchanged.

| Measure | Result |
| ------- | ------ |
| Lines asked (model: `noise` 68, `review` 0) | 68 |
| Answers | `remove` 64, `keep` 2, `fix` 2 |
| Removed, recorded `by="human"` | 64, exactly the lines answered `remove` |
| Recall on the gold spreads (5, 16, 41) | **94.1%** (same as M3-1) |
| Precision on the gold spreads | **100%** |
| CER / WER on the gold spreads | 1.3% / 5.4% (note before audit: 3.8% / 10.4%) |

What it says:

- **On the gold spreads the person agreed with the model on every line**, so
  the numbers equal the automatic removal of M3-2.
- **Outside gold the person overruled the model 4 times.** Kept as `fix`: the
  heading `k POST SCRIPTUM` (spread 43) and the prose line
  `f Self-reproduction. …` (spread 65). Kept: two printer's codes on the
  imprint page (spread 2, `2404187—100 ts`, `3489-150 ts`). `' MY BOOK TITLE`
  (spread 44), listed as real text on 2026-11-26, was answered `remove`.
- **These answers are labels.** They are the first measure of how often the
  model's `noise` is wrong outside gold (4 of 68 overruled here), and the
  input for calibrating `review` later (V2).

**Limits:** one reader, one pass, 68 lines; the gold result can't move,
because the person agreed with the model there. Precision on the gold spreads
only counts labelled lines (AU-3): a real line removed elsewhere shows in the
run file, not in this table.

### 2026-11-26: kept-line triage (M3-1)

Can a model find the noise the filter kept, without calling real text noise?
`deepseek-chat`, JSON mode, temperature 0. Selection: kept OCR lines with a
score below 40 or a letter share below 0.6, which is 473 lines (8.8% of the
kept OCR lines). Each is shown with 2 note lines before and after. 24 batches
of 20, with 3 decoys each (seed 0): lines the filter removed, under their own
line numbers, placed at a random spot in their own spread. 5 requests at once,
120 s per attempt.

| Measure | Result |
| ------- | ------ |
| Batches accepted by the gate | 24 of 24 |
| Verdicts on the 473 suspects | `noise` 68, `keep` 405, `review` 0 |
| Gold spreads (5, 16, 41): missed-noise lines selected | 16 of 18 |
| … of those judged `noise` | 16 of 16 |
| Recall on the gold spreads | 47.1% → **94.1%** |
| Real lines on the gold spreads judged `noise` | **0** of 18 selected |
| Decoys judged `noise` | 69 of 72 (`keep` 3) |
| Tokens (as reported by the API) | 89,037 in (17,024 of them cache hits), 13,703 out |

What it says:

- **On the gold spreads it does what it should.** Every selected noise line
  is caught, and no real line is called noise. The two lines it can't reach
  aren't selected: `| CONCLUSIONS 53` and `a` score high.
- **The decoy check failed, but mostly on the filter's mistakes.** Of the 3
  decoys judged `keep`, two are real table-of-contents entries the filter had
  removed as running heads: `GLOSSARY 138` (spread 45, after
  `APPENDIX: The Nervous System 124`) and `INDEX OF NAMES 141` (spread 4,
  after `BIBLIOGRAPHY 139`). The model was right; removed lines aren't all
  noise outside the gold spreads, so they aren't sound decoys. The third,
  `XX INTRODUCTION`, is a real running head: a model miss. The 2026-11-18
  run had judged all three removals `noise`.
- **Outside the gold spreads it calls some real text noise.** Checked by eye,
  52 of the 68 `noise` verdicts are outside the gold spreads. At least 3 are
  real: the section headings `k POST SCRIPTUM` (spread 43) and
  `' MY BOOK TITLE` (spread 44), and a line of prose,
  `f Self-reproduction. Self-reproduction takes place when a unity produces`
  (spread 65), called a running head. The rest read as garble or running
  heads. It never answered `review`.

**Limits:** one book, one model, one run, three gold spreads with 18 noise
lines; the gold result is strong but small. Precision outside the gold
spreads is a hand check, not a measurement. Decoys from `removed.json`
assume the filter's removals are noise, which this run shows is false for
some table-of-contents lines.

*2026-11-27:* decoys now come only from the filter rules with no known hit on
real text (`symbols`, `short_fragment`, `roman_page_number`). Re-scored with
that rule, this run's decoys pass: 41 of 41 judged `noise`. All three misses
came from rule 4. Not a new run: the same verdicts, counted again.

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
