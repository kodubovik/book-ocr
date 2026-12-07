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

Last reviewed: 2026-12-07.

## Layers → modules

| Layer (vault) | Target job | As-built | Status |
| --- | --- | --- | --- |
| 1 Physical / image | Deskew, dewarp, crop page edges, denoise. Split spreads | `ocr.process_page`: render with `pdftoppm`, split into exact halves with `pdftoppm -x/-y/-W/-H` | **Split only.** No deskew, crop or denoise. A failed crop gives a failed spread (gap 6, closed) |
| 2 Layout | Region map with *roles* (running-head band, page-number band, body, footnotes), from a per-book template | Nothing. Running heads are found later by text rules in `noise_filter` | **Missing** |
| 3 Text + typography | Engine behind an interface: region image → styled lines (`OcrLine`) | `ocr.ocr_tsv`: tesseract TSV → `OcrLine`s (words with box and confidence, a computed line score). No engine interface yet, and no style | **Works** (gap 2 closed) |
| — Assembly | Filter at assembly by role, non-destructively | `assemble.assemble_note` + `noise_filter.cleanup_note`: text-only rules on the joined note | **Works; removals recorded** in `<note>.removed.json` (no roles yet, see gap 4). Every line, with a permanent number, score and status, in `<note>.lines.json` (decision 36), the input for kept-line triage. `audit` (M3-2) renders `<note>.audited.md` from `lines.json`; `filter` still rewrites the note's text in place |
| — LLM evaluator | Deterministic code picks the input (removed lines; since M3-1 also suspicious kept lines; later non-words), the LLM judges it, a typed response model validates the answer. The result is a report. It never writes the note | `llm/models.py` + `llm/validator.py`: the response model (`RemovedAnswer`, one verdict per line: `noise`, `restore` or `review`) and the gate `validate_response(raw, requested)`, which returns `Accepted` or a typed `Rejected` and never raises. `llm/request.py` (batches, decoys, prompt), `llm/client.py` (`httpx`, `TransientError`/`HttpError`), `llm/evaluator.py` (semaphore, per-attempt timeout, retries with back-off; failures are `Rejected` values), `llm/report.py`, `ocr-pipeline llm-eval`. Kept lines (M3-1): `llm/suspect.py` (`SuspectLine`), `llm/kept.py` (selection, decoys, batches, prompt, K-f scores), `KeptAnswer` through the same gate, `llm-eval --kept`; reports carry token usage | **Works** (gap 7 closed). Input: removed lines, and kept lines since M3-1. A batch version of Layer 4's Node 2, without LangGraph or HITL |
| 4 Audit | LangGraph state machine: anomaly scan → LLM evaluation → HITL triage → frontmatter | `graph/` (`ocr-pipeline audit`, decisions 37, 38, 40): `select` (M3-1's selection rule as the anomaly scan) → one `Send` task per batch (`evaluate`, through the gate) → `route` (a node returning `Command(goto=…)`) → `review` (a person answers each `noise`/`review` line: `interrupt`, remove / keep / fix) → `apply` (only the `remove` lines, to new `<note>.audited.*` files; skipped when there are none) → `report` (writes the run file). State (`graph/state.py`) checkpointed in SQLite after every step and every answer; `--resume`, `--from-run` | **Mostly built** (M3-2, M3-3). LLM evaluation, human triage with stop/resume, and a non-destructive apply work. No frontmatter step. The anomaly scan is one rule on kept lines. `fix` lines are only listed (correction is V2) |
| — Evaluation harness | Score output on real pages; compare engines | `evaluate.py` + `metrics.py` (`ocr-pipeline eval`): CER/WER, removal precision/recall and missed noise against 3 local gold spreads; unit tests and a 2-page real-tool smoke run in `check.sh` | **Works** (gap 3, closed). Also scores an audited note: a labelled missed-noise line that `audit` removed counts as caught. Results: [`evaluation.md`](evaluation.md). No engine comparison yet |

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
                                             ├─► removed lines → <note>.removed.json
                                             └─► all lines + score, status → <note>.lines.json
```

**Beside the note path** (all built; all only read the note and its files).

```text
final note ──────────────┐
<note>.removed.json ─────┼─► harness (vs. local gold spreads) ─► CER/WER, removal P/R, missed noise
                         └─► batches + decoys ─► LLM ─► gate ─► Accepted / Rejected[] ─► report (decoys, gold)
<note>.lines.json ─► suspects + context, removed lines as decoys ─► LLM ─► gate (KeptAnswer) ─► report (recall, K-f checks)
```

**`audit` (M3-2, human review M3-3)** reads the same files and writes new
ones beside them; the inputs stay byte-identical:

```text
<note>.lines.json ─► select ─► Send × batch ─► evaluate (LLM + gate, or a saved report)
   ─► route ─┬─► review ⏸ one question per `noise`/`review` line: remove / keep / fix
             │     ├─► apply (any `remove`) ─► <note>.audited.md, .audited.lines.json, .audited.removed.json
             │     └───────────────────────────►┐
             └─────────────────────────────────►└─► report ─► console summary, <note>.audited.run.json
                                                              (answers, reasons, `fix` list), LLM report
   state checkpointed after every step and every answer ─► data/work/audit.sqlite
```

The graph itself, drawn by LangGraph from `build_graph()` (dashed edges are
conditional: `fan_out` sends one task per batch; `route` and `review` pick
the next node with `Command`).
`tests/test_graph_diagram.py` fails when it no longer matches the code; to
redraw it, run the command in that test's docstring.

<!-- audit-graph: generated, don't edit by hand -->
```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	select(select)
	evaluate(evaluate)
	route(route)
	review(review)
	apply(apply)
	report(report)
	__end__([<p>__end__</p>]):::last
	__start__ --> select;
	apply --> report;
	evaluate --> route;
	review -.-> apply;
	review -.-> report;
	route -.-> report;
	route -.-> review;
	select -.-> evaluate;
	report --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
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
   of them real text. Since 2026-11-25 each
   entry also says which rule removed the line (decision 36).
6. ~~**Silent failures.**~~ **Closed 2026-10-26** (README decision 24). A
   failed render, crop or tesseract call gives a failed spread with its
   reason, and the page images are kept. An unreadable PDF stops the run with
   a one-line error instead of becoming a one-page run.
3. ~~**No quality measurement.**~~ **Closed 2026-10-28** (README decisions
   25, 26). `ocr-pipeline eval` scores the note against hand-corrected
   spreads 5, 16 and 41. Baseline: pooled CER 3.8%, WER 10.4%, removal
   precision 100%, recall 47.1% (see [`evaluation.md`](evaluation.md)). Not
   yet, and **V2** (decision 39): comparing engines or settings (e.g. `eng+spa`). That is what the
   project's central claim needs (*What This Tool Is For* marks it
   **[unknown]**: that it beats the general tools on these books), and
   *Thin-Layer* says engine swapping is only meaningful with a harness.
2. ~~**Geometry is lost in Layer 3.**~~ **Closed 2026-11-05** (README
   decisions 29, 30). `ocr_tsv` is the tesseract adapter: it returns `OcrLine`s
   whose words keep their box and confidence, and `SpreadResult` holds them.
   Paragraph breaks and hyphen stitching moved to `to_markdown()`; the full
   Maturana note came out unchanged. Not yet: style and role on a line (**V2**,
   decision 39), and nothing reads the boxes so far; the line score feeds
   kept-line triage since M3-1.
7. ~~**No LLM boundary.**~~ **Closed 2026-11-18** (README decisions 31–35).
   `ocr-pipeline llm-eval` sends the removed lines to a model in batches
   with decoys, at most N requests at once, with a timeout per attempt and
   retries with back-off on network failures. Every reply goes through the
   gate (`validate_response`), and a failure is a `Rejected` value, never an
   exception. It writes a report, never the note. First full run (DeepSeek):
   13 of 13 batches accepted, 243 of 245 removals confirmed as noise and 2
   sent to review, decoys 39 of 39 restored (see
   [`evaluation.md`](evaluation.md)). The kept lines with a low score
   were added as a second input in M3-1 (2026-11-27): recall on the gold
   spreads 47.1% → 94.1%, no real line judged noise.
8. **Layer 4 has no human step.** *Closed 2026-12-07 (M3-3, README decision
   40; M3-2 decisions 37, 38 before it):* `ocr-pipeline audit` runs the
   kept-line triage as a LangGraph graph, checkpointed in SQLite. A person
   answers every `noise` and `review` line (`interrupt`, one per line;
   `--resume` continues at the next question), and only lines answered
   `remove` are applied, to separate `<note>.audited.*` files. This closes
   KT-2 (at least 3 of 52 real lines outside gold had been judged noise and
   removed with no person). Still open: the real replay with every line
   answered (M3-3 check 5), and `fix` lines are only listed (V2).
4. **Noise filtering is text-only.** **V2** (decision 39). The rules in `noise_filter` guess at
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
   harness can show whether they help. Not in V1.

Layer 4 (gap 8) builds on gaps 1, 2, 3 and 7. Gap 1 gives it a record of what was
removed, gap 2 gives positions and confidence, gap 3 gives a way to measure
whether its corrections help, and gap 7 gives a validated LLM call it can
wrap in a graph.

## Persistence

README decision 22 dropped the old `frag_*.txt` files, because nothing reused
them. The target design persists an intermediate: the draft note plus the audit
diff, read by Layer 4 and resumable after human review. Since M3-2 two
things persist:

- **The graph's state**, checkpointed after every step in
  `data/work/audit.sqlite` by LangGraph's serializer (decision 37). Only the
  graph reads it back, and only our own types are allowed out of it (an
  allowlist in `graph/build.py`). So the State is a `TypedDict` of the
  existing dataclasses, not Pydantic models. The serializer returns tuples as
  lists; code that compares ids rebuilds them first.
- **The audit diff**, as files beside the note: `.audited.lines.json` (every
  line with its status, `by="llm"` for the LLM's removals),
  `.audited.removed.json` and `.audited.run.json` (decision 38).

What *is* read back from disk as input goes through a boundary model, per
decision 20: the LLM's answers (gap 7), and a saved report replayed by
`audit --from-run`, whose verdicts are validated by the same answer models.

## Where the vault notes and the code disagree

These belong to the vault, so they're listed here for you to fix there. The
four items listed on 2026-10-15 were fixed in the vault on 2026-10-19; the two
listed on 2026-10-20 (*Pipeline Architecture → Next steps* order, and the
Month 2 plan putting the harness result in the README) were fixed on
2026-10-28.

**Open (2026-11-30):** README decision 39 moves layout roles (gaps 2 and 4),
an `OcrEngine` interface and comparing engines to **V2**, and publishes V1 at
the end of Month 3. The vault's roadmap (*Pipeline Architecture → Next
steps*, the Month 4+ plan) may still list them as the next V1 steps, and the
Month 3 monthly check said not to go public until P-2 has a scored result.
