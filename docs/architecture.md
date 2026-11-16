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

Last reviewed: 2026-11-11.

## Layers → modules

| Layer (vault) | Target job | As-built | Status |
| --- | --- | --- | --- |
| 1 Physical / image | Deskew, dewarp, crop page edges, denoise. Split spreads | `ocr.process_page`: render with `pdftoppm`, split into exact halves with `pdftoppm -x/-y/-W/-H` | **Split only.** No deskew, crop or denoise. A failed crop gives a failed spread (gap 6, closed) |
| 2 Layout | Region map with *roles* (running-head band, page-number band, body, footnotes), from a per-book template | Nothing. Running heads are found later by text rules in `noise_filter` | **Missing** |
| 3 Text + typography | Engine behind an interface: region image → styled lines (`OcrLine`) | `ocr.ocr_tsv`: tesseract TSV → `OcrLine`s (words with box and confidence, a computed line score). No engine interface yet, and no style | **Works** (gap 2 closed) |
| — Assembly | Filter at assembly by role, non-destructively | `assemble.assemble_note` + `noise_filter.cleanup_note`: text-only rules on the joined note | **Works; removals recorded** in `<note>.removed.json` (no roles yet, see gap 4) |
| — LLM evaluator | Deterministic code picks the input (removed lines; later low-confidence lines and non-words), the LLM judges it, a typed response model validates the answer. The result is a report. It never writes the note | `llm/models.py` + `llm/validator.py`: the response model (`LlmAnswer`, one verdict per line: `noise`, `restore` or `review`) and the gate `validate_response(raw, requested)`, which returns `Accepted` or a typed `Rejected` and never raises. No model call yet | **Gate works; evaluator missing** (gap 7, half closed). A batch version of Layer 4's Node 2, without LangGraph or HITL |
| 4 Audit | LangGraph state machine: anomaly scan → LLM evaluation → HITL triage → frontmatter | Nothing | **Not started** (by design, after Layers 1–3 and the evaluator) |
| — Evaluation harness | Score output on real pages; compare engines | `evaluate.py` + `metrics.py` (`ocr-pipeline eval`): CER/WER, removal precision/recall and missed noise against 3 local gold spreads; unit tests and a 2-page real-tool smoke run in `check.sh` | **Works** (gap 3, closed). Results: [`evaluation.md`](evaluation.md). No engine comparison yet |

The domain types are `models.SpreadResult`, which holds `OcrLine`s and is
engine-agnostic as the Thin-Layer note asks, and the LLM answer models in
`llm/models.py`. The answer models are Pydantic, because the answer is external
input (decision 20).

## Data path

**Today:**

```text
PDF page ─ pdftoppm ─► PNG halves ─ tesseract TSV ─► OcrLine[] (per half)
   ─► SpreadResult(page, status, left, right)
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
2. ~~**Geometry is lost in Layer 3.**~~ **Closed 2026-11-05** (README
   decisions 29, 30). `ocr_tsv` is the tesseract adapter: it returns `OcrLine`s
   whose words keep their box and confidence, and `SpreadResult` holds them.
   Paragraph breaks and hyphen stitching moved to `to_markdown()`; the full
   Maturana note came out unchanged. Not yet: style and role on a line, and
   nothing reads the boxes or the line score so far.
7. **LLM boundary: output side done, the call is missing.** *Half closed
   2026-11-11* (README decision 33). The output check exists:
   `validate_response` parses the reply into `LlmAnswer` and rejects the whole
   batch on malformed JSON, a wrong shape, or a line that wasn't requested,
   is missing or is answered twice. It returns the rejection as a value, with a
   kind, a message and the raw reply. Example tests pin each rule, and
   Hypothesis properties state that it never raises, accepts exactly the
   requested lines, and gives each kind of broken answer its own rejection.
   Real replies from three models (two cloud, one local) went through it.
   *Still missing:* the async evaluator (bounded concurrency, timeouts,
   retries) that builds the request from the removed lines, calls the model,
   and writes a report, never the note. The harness and decoys score its
   answers. The low-confidence lines can be a second input, now that lines
   carry a score.
4. **Noise filtering is text-only.** The rules in `noise_filter` guess at
   roles from the text alone. With gap 2 closed, rules can tag a role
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
four items listed on 2026-10-15 were fixed in the vault on 2026-10-19; the two
listed on 2026-10-20 (*Pipeline Architecture → Next steps* order, and the
Month 2 plan putting the harness result in the README) were fixed on
2026-10-28. **None open.**
