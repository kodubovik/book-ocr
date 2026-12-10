# Architecture

How a scanned book becomes a Markdown note, and what each part does.

## Pipeline

```text
PDF page ─ pdftoppm ─► page image (or two halves of a spread)
   ─ tesseract TSV ─► lines with words, boxes and confidence
   ─► Markdown per page ─► joined note
   ─ noise rules (per-book config) ─► final note
        ├─► <note>.removed.json   every removed line, with the rule that removed it
        └─► <note>.lines.json     every line, with a permanent number, OCR score and status
```

Nothing is deleted for good: the note is rendered from `lines.json`, where a
removed line is only marked, so every step can be checked and undone.

Two tools read these files and never change them:

- `eval` scores the note against hand-corrected gold pages
  ([evaluation](evaluation.md)).
- `llm-eval` has a model judge the removed lines, or the suspicious kept
  ones, and writes a report.

`audit` builds on the same LLM step and adds a person (below). It writes its
result to new `<note>.audited.*` files.

## Modules

| Module | Job |
| ------ | --- |
| `cli.py` | Commands: `run`, `filter`, `config`, `eval`, `llm-eval`, `audit` |
| `config.py` | One validated settings model per command |
| `book.py`, `default_book.toml` | Per-book config: metadata, gold folder and every noise rule. Default → book file → flags |
| `ocr.py` | Render a page, split a spread, run tesseract, parse its TSV into `OcrLine`s |
| `models.py` | `SpreadResult` and `OcrLine`: engine-neutral OCR results |
| `assemble.py` | Join pages into the note; write `removed.json` and `lines.json` |
| `noise_filter.py` | The noise rules |
| `evaluate.py`, `metrics.py` | CER/WER and removal precision/recall against gold |
| `llm/` | The LLM boundary: requests, client, validation gate, evaluator, reports |
| `graph/` | The `audit` graph (LangGraph): state, nodes, checkpointed runs |

## Noise rules

Nine rules, each a table in the config with its own values and `enabled`.
Rules 1-8 remove a line (the first match names the removal); rule 9 cleans
a kept one.

1. `symbols`: punctuation-only fragments (`|`, `}`)
2. `roman_page_number`: `xiv` on its own line
3. `page_number_head`: page number + an all-caps head (`280 HISTORY OF …`)
4. `head_with_page_marker`: a known head with a page marker (`BIBLIOGRAPHY 139`)
5. `running_head_with_page`: a known running head + page number (`CHAPTER TITLE 87`)
6. `caps_garble`: long all-caps garble from page edges
7. `short_fragment`: very short fragments (`th`, `a Ta le`)
8. `short_caps`: very short all-caps junk (`G`, `XII`)
9. `dot_leaders`: cut dot leaders out of table and contents rows

The default file holds only generic values. A book's own running heads go
in its config file (`config/example.toml` shows the format), and
`ocr-pipeline config --book <file>` prints every rule in effect.

## LLM boundary

Deterministic code chooses what the model sees, and checks everything it
says:

- **Input.** Lines are sent in batches with their neighbours as context.
  Each batch also holds a few known noise lines as decoys, so a model that
  answers carelessly shows up in the report.
- **Gate.** Every reply is parsed into a typed answer model (Pydantic) and
  checked: one verdict per requested line, no extra lines. A failure becomes
  a typed `Rejected` value, never an exception, and a rejected batch is
  listed and skipped.
- **Calls.** `httpx` with a limit on concurrent requests, a timeout per
  attempt and retries with back-off. Providers: DeepSeek, Gemini, or a local
  model through Ollama.

## Audit graph

`ocr-pipeline audit` runs the triage as a LangGraph graph: select suspicious
kept lines → judge them in parallel batches → route each verdict → ask a
person about every line the model calls noise → apply only the lines
answered `remove` → report. The state is checkpointed in SQLite after every
step and every answer, so a run can stop mid-review and continue with
`audit --resume <run id>`. `audit --from-run` replays a saved model report
without a new model call.

Dashed edges are conditional (`tests/test_graph_diagram.py` keeps this
drawing in step with the code):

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

## Not built yet

- **Layout.** Running heads and page numbers are found from text alone; the
  OCR boxes aren't used for roles (head band, body, footnotes) yet.
- **Image clean-up.** No deskew, crop or denoise before OCR.
- **OCR correction.** Lines a person marks `fix` are listed, not corrected.
- **Other engines.** tesseract only; no engine interface or comparison yet.
