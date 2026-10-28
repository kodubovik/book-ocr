# Architecture: target vs. as-built

This file compares the target design with the code as it is today. The
**target design** lives in the Obsidian vault (`Books/Pipeline Architecture/`).
The main notes are *Pipeline Architecture*, *Thin-Layer Architecture — Build
vs. Rent* and *What This Tool Is For*. *Deterministic vs. LLM Boundaries in
Document Pipelines* (`AI Transformation/`) refines how Layer 4 picks the LLM's
input and checks its output. This file doesn't repeat their reasoning. It
records which parts of that design exist in code, which don't, and in what
order the gaps should close.

Other files have other jobs:

- **Decisions**, with dates and reasons, go in the README Decisions table.
- **Status, next steps and review findings** go in `review.md` (local).
- **Design reasoning** (why four layers, build vs. rent) stays in the vault.

Last reviewed: 2026-10-28.

## Layers → modules

| Layer (vault) | Target job | As-built | Status |
| --- | --- | --- | --- |
| 1 Physical / image | Deskew, dewarp, crop page edges, denoise. Split spreads | `ocr.process_page`: render with `pdftoppm`, split into exact halves with `pdftoppm -x/-y/-W/-H` | **Split only.** No deskew, crop or denoise. A failed crop gives a failed spread (gap 6, closed) |
| 2 Layout | Region map with *roles* (running-head band, page-number band, body, footnotes), from a per-book template | Nothing. Running heads are found later by text rules in `noise_filter` | **Missing** |
| 3 Text + typography | Engine behind an interface: region image → styled lines (`OcrLine`) | `ocr.ocr_tsv`: tesseract TSV → paragraphs as a single `str` | **Works, but loses data** (see gap 2) |
| — Assembly | Filter at assembly by role, non-destructively | `assemble.assemble_note` + `noise_filter.cleanup_note`: text-only rules on the joined note | **Works; removals recorded** in `<note>.removed.json` (no roles yet, see gap 4) |
| — LLM evaluator | Deterministic code picks the input (removed lines; later low-confidence lines and non-words), the LLM judges it, a typed response model validates the answer. The result is a report. It never writes the note | Nothing | **Missing** (see gap 7). A batch version of Layer 4's Node 2, without LangGraph or HITL |
| 4 Audit | LangGraph state machine: anomaly scan → LLM evaluation → HITL triage → frontmatter | Nothing | **Not started** (by design, after Layers 1–3 and the evaluator) |
| — Evaluation harness | Score output on real pages; compare engines | `evaluate.py` + `metrics.py` (`ocr-pipeline eval`): CER/WER, removal precision/recall and missed noise against 3 local gold spreads; unit tests (97) and a 2-page real-tool smoke run in `check.sh` | **Works** (gap 3, closed). Results: [`evaluation.md`](evaluation.md). No engine comparison yet |

`models.SpreadResult` is the only domain type so far. It's engine-agnostic,
which is what the Thin-Layer note asks for, but it holds plain strings.

## Data path

**Today:**

```text
PDF page ─ pdftoppm ─► PNG halves ─ tesseract TSV ─► str (per half)
   ─► SpreadResult(page, success, left, right)
   ─► Markdown per spread ─► joined note ─ cleanup_note ─► final note
                                             └─► removed lines → <note>.removed.json
```

**Next** (the harness is built, the evaluator isn't; both sit beside the note path and only read it):

```text
final note ──────────────┐
<note>.removed.json ─────┼─► harness (vs. local gold spreads) ─► CER/WER, removal P/R, missed noise
                         └─► LLM evaluator ─► validated LlmCandidate[] ─► report (scored by the harness)
```

**Target** (vault: *Critical design constraint*, *Layer 4 Architecture*):

```text
PDF page ─► image ops ─► region map (roles) ─► engine adapter ─► OcrLine[]
   (text, bbox, confidence, style, role)
   ─► assembly filters by role, keeps an exclusion record
   ─► draft note + audit diff ─► Layer 4 (anomaly scan, LLM, HITL) ─► final note
```

## Gaps, in priority order

The numbers are stable IDs that other files refer to. The list itself is in
priority order.

1. ~~**No exclusion record.**~~ **Closed 2026-10-15** (README decision 23).
   Every removal goes to `<note>.removed.json` with its spread, line number
   and text. `run` replaces the record and `filter` appends to it. On the
   real Maturana scan it recorded 245 removals across 82 of 85 spreads, none
   of them real text. Still missing: *which rule* removed each line. That
   comes with roles (gap 4).
6. ~~**Silent failures.**~~ **Closed 2026-10-26** (README decision 24). A
   failed render, crop or tesseract call gives a failed spread with its
   reason, and the page images are kept. An unreadable PDF stops the run with
   a one-line error instead of becoming a one-page run.
3. ~~**No quality measurement.**~~ **Closed 2026-10-28** (README decisions
   25, 26). `ocr-pipeline eval` scores the note against hand-corrected
   spreads 5, 16 and 41. Baseline: pooled CER 3.8%, WER 10.4%, removal
   precision 100%, recall 47.1% (see [`evaluation.md`](evaluation.md)). Not
   yet: comparing engines or settings (e.g. `eng+spa`). That is what the
   project's central claim needs (*What This Tool Is For* marks it
   **[unknown]**: that it beats the general tools on these books), and
   *Thin-Layer* says engine swapping is only meaningful with a harness.
2. **Geometry is lost in Layer 3.** `ocr_tsv` reads `block_num`, `par_num`,
   `line_num` and `left` only to sort words, then returns a string. Bounding
   boxes, confidence and tesseract's line structure are gone after that, so
   no later stage can reason about *where* a line was or how sure the engine
   was. This is also what blocks the boundary note's per-line trust score.
   *Step:* add an `OcrLine` model (text, bbox, confidence, later style and
   role) and make `ocr_tsv` the tesseract adapter that produces it.
   `SpreadResult` then holds lines. Markdown rendering stays in
   `to_markdown()` / `assemble`.
7. **No LLM boundary in code.** The boundary note's design (code selects the
   input, code checks the output) has no implementation, and no artifact
   calls a model yet. *Step:* an `LlmCandidate` response model with a
   validator that rejects anything not requested, and an async evaluator
   (bounded concurrency, timeouts, retries) that writes a report and never
   the note. Its first input is the removed lines, which exist today. The
   low-confidence lines come once gap 2 closes. The harness scores its
   answers.
4. **Noise filtering is text-only.** The rules in `noise_filter` guess at
   roles from the text alone. Once gap 2 is closed, rules can tag a role
   instead of deleting, and use position (head and number bands). That's the
   first real piece of Layer 2. The per-book phrases (`NOISE_HEAD_PHRASES`,
   `NOISE_RUNNING_HEADS`) move into the per-book template YAML (open question
   in the README). *Evidence (Maturana run, 2026-10-15):* the two kinds of
   noise that survive the filter are both regions, not lines: garble from a
   figure (spread 5, 16 lines around "Metabolites", deleted by hand in the
   vault note) and mixed-case garble at a page edge (spread 16). Neither can
   be caught by more text rules without risking real text. *Parked until
   after Month 2*, since it isn't on that checklist. *Measured
   (2026-10-28):* the filter never removed real text in the sample, but its
   recall is 47.1%; 15 of the 18 missed lines are figure garble on spread 5.
5. **Layer 1 image ops.** Deskew, crop and denoise. Lower priority until the
   harness can show whether they help.

Layer 4 builds on gaps 1, 2, 3 and 7. Gap 1 gives it a record of what was
removed, gap 2 gives positions and confidence, gap 3 gives a way to measure
whether its corrections help, and gap 7 gives a validated LLM call it can
wrap in a graph.

## Persistence

README decision 22 dropped the old `frag_*.txt` files, because nothing reused
them. The target design does persist an intermediate: the draft note plus the
audit diff, read by Layer 4 and resumable after human review. When that
arrives, it will be structured data (JSON) read back from disk. That's a
boundary, so per decision 20 its model should be a Pydantic `BaseModel`, not a
dataclass. The same goes for the LLM's answers (gap 7): they're external
input, so they're validated at the boundary.

## Where the vault notes and the code disagree

These belong to the vault, so they're listed here for you to fix there. The
four items listed on 2026-10-15 were fixed in the vault on 2026-10-19.

- **Pipeline Architecture → Next steps** puts Layer 2 roles first, then
  `OcrLine`, then the harness. The Month 2 plan, and the order above, put the
  harness first and leave Layer 2 for after Month 2. The same bullet calls
  Layer 2 the "first gap in `docs/architecture.md`". It's gap 4.
- **2026-10-19 Month 2 Study and Execution Plan, Theme C** says one line of
  the harness result goes in the repo README. The README holds no status or
  baseline numbers (`CLAUDE.md`). Decided 2026-10-28: the result goes in
  [`evaluation.md`](evaluation.md) (README decision 26), with a pointer from
  the README. The vault plan still says the README.
