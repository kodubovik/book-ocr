# ocr-pipeline

Deterministic OCR pipeline: scanned PDFs → clean Markdown notes with YAML
frontmatter. The first use case is spread-scanned books, with two book pages
per PDF page.

How the book case works: render each PDF page at 300 DPI with `pdftoppm` →
split it into left and right halves → run `tesseract` in TSV mode → rebuild
paragraphs → one `SpreadResult` per spread → assemble one note → strip
running heads, page numbers and gutter junk. A spread that fails to render is
marked `_[render failed]_` in the note, and the run continues.

This is also the Month 1 learning project from the AI Transformation plan.
See `CLAUDE.md` for how the work is split between hand-written code (Layer 1)
and AI-generated code (Layer 2). The structural decisions follow the Obsidian
note *Python Project Structure & Decisions*.

This README holds architecture and key decisions only. How the pipeline is
built is in [`docs/architecture.md`](docs/architecture.md); how the output is
scored against hand-corrected text, and the current results, are in
[`docs/evaluation.md`](docs/evaluation.md). Both show the current state and
change at a release. Their working versions (target design vs. as-built,
the dated evaluation log) are local and gitignored, in `notes/`, as is
day-to-day tracking (`review.md`).

## Setup

System tools:

```sh
brew install tesseract poppler
curl -LsSf https://astral.sh/uv/install.sh | sh   # prebuilt uv; `brew install uv` may compile LLVM from source
```

```sh
uv sync                      # create .venv, install the package (editable) + dev tools
uv run mypy                  # strict type check (config in pyproject.toml)
uv run ruff check .          # lint
uv run pytest                # tests (no tesseract/poppler needed; OCR is stubbed)
```

`uv sync` also installs `langgraph` and `langgraph-checkpoint-sqlite`, which
`audit` uses for its graph and checkpoints (decision 37).

Before asking for a review, run `./check.sh`. It runs ruff (lint and format),
mypy and pytest, then a smoke run with the real tools on a generated 2-page
PDF: a normal run, a tesseract failure and a page past the end. It exits 1 if
any step fails. `./check.sh --no-smoke` skips the real-tool run.

## Usage

```sh
uv run ocr-pipeline run book.pdf "out/My Book" data/work/ \
    --title "My Book" --author "Someone" --source "scanned copy" --lang eng

uv run ocr-pipeline run book.pdf part.md data/work/ --start 10 --end 20   # page range
uv run ocr-pipeline run book.pdf body.md data/work/ --no-header           # spreads only

uv run ocr-pipeline filter note.md --dry-run   # preview filter
uv run ocr-pipeline filter note.md             # clean in place
uv run ocr-pipeline filter note.md --no-remove-blank-lines   # keep blank runs

uv run ocr-pipeline eval note.md data/gold/                   # score against gold
uv run ocr-pipeline llm-eval note.md --provider deepseek      # a model judges the removals
uv run ocr-pipeline audit note.md --provider deepseek         # judge kept lines, apply noise
uv run ocr-pipeline audit note.md --from-run data/work/llm_runs/<report>.json   # replay, no call
uv run ocr-pipeline audit --resume <run id>                   # continue a stopped run
```

The output file gets the `--format` extension (`.md`) appended unless its
name already ends in it: `My Book` → `My Book.md`, `note.txt` → `note.txt.md`.

Each `run` also writes `<note>.removed.json` next to the note: every line the
noise filter removed, with its spread, line number, score, and what removed it
(and by which rule). `filter` adds a new run to that file instead of replacing
it.

`run` also writes `<note>.lines.json`: every line of the unfiltered note, with
a permanent line number, its spread, text, score (the lowest word confidence)
and status (`kept` or `filtered`). The note shows the kept lines. `filter`
marks lines there too. If the note is edited by hand, the file is stale:
`filter` warns and leaves it alone. `run` rebuilds both, but overwrites the
edits.

`llm-eval` sends those removed lines to a model in batches, with real body
lines mixed in as decoys, and writes a JSON report to `data/work/llm_runs/`.
It never changes the note. Providers: `gemini`, `deepseek` (keys from
`GEMINI_API_KEY`, `DEEPSEEK_API_KEY`) and `local` (Ollama at `LOCAL_LLM_URL`).

`llm-eval --kept` judges the other side: the kept lines that look like noise
(from `<note>.lines.json`, decision 36), each with two lines of context, with
known noise from the removed lines hidden among them as decoys. On the gold
spreads it reports recall before and after, and any real line the model
called noise. Every report also records the tokens the API said it used, per
batch and in total.

`audit` runs the kept-line triage as a LangGraph graph and applies the result
(decisions 37, 38). Every `noise` verdict is applied; `review` lines are
listed, not applied. It writes `<note>.audited.md` with its `.lines.json`,
`.removed.json` and `.run.json` next to the note, and leaves the input files
as they are. It prints a run id; `--resume <id>` continues a stopped run from
its last checkpoint (`data/work/audit.sqlite`) without repeating finished LLM
calls. `--from-run` replays the verdicts of a saved `llm-eval --kept` report.

`uv run python -m ocr_pipeline ...` works too.

Test corpus: *Autopoiesis and Cognition* by Maturana & Varela.

## Layout

```text
src/ocr_pipeline/
├── __init__.py       package marker
├── __main__.py       `python -m ocr_pipeline`
├── cli.py            argparse subcommands (run / filter / eval / llm-eval / audit) + orchestration
├── config.py         PipelineConfig, FilterOnlyConfig, EvalConfig, LlmEvalConfig (Pydantic)
├── models.py         SpreadResult: one spread's OCR outcome (Layer 1)
├── tools.py          tesseract/poppler discovery, subprocess helpers
├── ocr.py            render + split a spread, tesseract TSV → paragraphs
├── noise_filter.py   running-head / page-number / junk rules
├── assemble.py       frontmatter + SpreadResults → one note
├── metrics.py        CER/WER: normalisation + edit distance (rapidfuzz)
├── evaluate.py       harness: note + removal record vs. local gold spreads
├── llm/              LLM evaluator (M2-7 gate, M2-8 evaluator, M3-1 kept lines): a report, never the note
│   ├── models.py     answer models (RemovedAnswer, KeptAnswer, verdicts), Accepted / Rejected
│   ├── validator.py  the gate: validate_response(raw, requested, answer model)
│   ├── request.py    removed lines, decoys, batches, the prompt
│   ├── suspect.py    SuspectLine: one kept line to judge, with its context
│   ├── kept.py       kept-line triage: selection, decoys, batches, prompt, K-f scores
│   ├── client.py     httpx call to an OpenAI-compatible endpoint; error sorting; token usage
│   ├── evaluator.py  async core: concurrency, timeouts, retries
│   └── report.py     JSON report; verdict, decoy and gold scores
├── graph/            M3-2 `audit`: LangGraph state machine over the kept-line triage
│   ├── state.py      State: the graph's typed state (Layer 1)
│   └── …             nodes, graph, apply/render of the audited files
└── py.typed          ships type info (PEP 561)
legacy/
└── ocr-book-pipeline.py   original single-file script, kept for reference
docs/
├── architecture.md        pipeline, modules, noise rules, LLM boundary, audit graph
└── evaluation.md          method, gold rules, current results per book
tests/
├── conftest.py            shared fixtures (fake `run`, config factory)
├── fixtures/              sample tesseract TSV
└── test_*.py              noise rules, ocr_tsv parsing, models, assembly, CLI
check.sh                   pre-review gate: lint, types, tests, real-tool smoke run
```

`legacy/` is excluded from mypy and ruff. Leave it untouched.

---

## Decisions

| # | Date | Decision | Why |
| - | ---- | -------- | --- |
| 1 | 2026-09-26 | **uv** is the project manager, installed with the standalone installer rather than Homebrew | One tool covers interpreter, venv, lockfile and running. `brew install uv` tried to compile LLVM and Rust from source. |
| 2 | 2026-09-26 | **Develop on 3.13** (`.python-version`), **support `>=3.11`** (`requires-python`), and have **mypy check against 3.11** | The dev interpreter is reproducible, and mypy flags any syntax newer than 3.11 that would break the compatibility promise |
| 3 | 2026-09-26 | **src layout**, using hatchling as the build backend | Stops code being imported by accident from the working directory, and forces an installed package (see the Obsidian structure note, decision 1) |
| 4 | 2026-09-26 | **Generic name**: `ocr-pipeline` for the distribution and CLI, `ocr_pipeline` for imports | Books are the first use case, not the only one |
| 5 | 2026-09-26 | **Keep the original script** in `legacy/`, untouched and excluded from mypy and ruff. The Obsidian vault copy also stays as a historical snapshot. | Reference for how the pipeline behaved before the refactor |
| 6 | 2026-09-26 | **Only create modules that have real code.** `layer1_image` and `layer2_layout` wait until there's code for them. | Empty files are noise. `ocr.py` gets split along the four-layer architecture when it grows. |
| 7 | 2026-09-26 | **No side effects on import.** The tool-presence check (`check_tools()`) runs from the CLI, not at module level. | `import` runs the module body. A `sys.exit()` there would break pytest collection and reuse. `--filter-only` no longer needs tesseract. |
| 8 | 2026-09-26 | **`cli.py` only orchestrates.** Note assembly moved into `assemble.assemble_note()`. | Module-per-responsibility (structure note, decision 3). Since 2026-10-14 it renders the collected `SpreadResult`s (decision 22). |
| 9 | 2026-09-26 | **Keep `ThreadPoolExecutor`**, not `ProcessPoolExecutor` | The heavy work runs in `tesseract` and `pdftoppm` subprocesses, which don't hold the GIL. Threads are cheaper and enough. |
| 10 | 2026-09-26 | **Add dependencies only when first used**: `pydantic-settings` and `rich` wait | The lockfile reflects what the code actually imports |
| 11 | 2026-09-26 | **Tooling:** mypy `strict` with the pydantic plugin; ruff rules `E F I UP B SIM`; pytest | Matches the structure note's decision 7 (the Composer-ecosystem equivalents) |
| 12 | 2026-09-26 | ~~**The `Future` scoping bug in `cli.py` is left in on purpose**~~ Resolved 2026-10-01: fixed as a Layer 1 exercise | It was a Layer 1 exercise, so it was for you to diagnose, not for Claude to fix |
| 13 | 2026-09-28 | **Pydantic, not dataclasses, for config.** Models are `frozen=True`, `extra="forbid"` | Config is external input (CLI now, YAML or env later), so it needs validation at the boundary. Frozen because it's shared across worker threads. `forbid` catches typos in field names. |
| 14 | 2026-09-28 | **Subcommands `run` and `filter`**, one model each (`PipelineConfig`, `FilterOnlyConfig`), with a shared `_BaseConfig` for `extra_heads` | Avoids one model full of fields that are `None` in one mode. Replaces the `--filter-only FILE` flag. |
| 15 | 2026-09-28 | **The model is the single source of defaults.** argparse options have no defaults, and `None` values are dropped before `model_validate` | The model can be built the same way from YAML or tests. There's no drift between argparse and model defaults. |
| 16 | 2026-09-28 | **Paths are normalised in the model** with the `ResolvedPath = Annotated[Path, AfterValidator(...)]` type (`expanduser().resolve()`) | Downstream code always gets absolute paths. Replaces the `os.path.abspath` mutations, which frozen models don't allow. |
| 17 | 2026-09-28 | **`out_file` policy: append the format extension unless the name already ends in it** (case-insensitive); never replace | Never loses part of a name (`Vol. 2` → `Vol. 2.md`, not `Vol.md`), is deterministic, and needs no "real extension?" guessing. Cost: `note.txt` → `note.txt.md`. |
| 18 | 2026-09-28 | **`total_pages` and `end` hold what the user asked for** (`int \| None`). The actual range is resolved at runtime after `pdfinfo`. The `start <= end` check runs only when `end` is given. | Config holds input, not state the program computes later |
| 19 | 2026-09-28 | **`title` defaults to the PDF's stem** through a `ValidationInfo` field validator (`validate_default=True`) | The config always holds the final title, so downstream code reads `config.title` |
| 20 | 2026-10-14 | **`SpreadResult` is a frozen stdlib `@dataclass`**, not Pydantic | It's built by our own code from values that are already trusted, so there's no boundary to validate. mypy checks the types statically instead of Pydantic coercing them at runtime. Frozen, with immutable field types, because results cross threads through futures. Pydantic (`BaseModel`) would earn its place only if results were persisted and read back (see decision 22). |
| 21 | 2026-10-14 | **A failed spread is data, not an exception**: `SpreadResult.success: bool` (required, no default), with `left`/`right` as plain `str` | A render failure is an expected outcome of OCR-ing a book. Raising would make `f.result()` abort the whole run at the first bad page. One flag is the single source of truth (no `None` texts or error lists that could contradict it). It becomes a `Literal`/`Enum` once a second failure kind is detected. |
| 22 | 2026-10-14 | **No intermediate fragment files.** `process_page` returns its result, every run writes the note for the requested range (partial runs included), and `--no-header` writes only the spreads. Only page images go through the work dir. | Nothing ever reused the old `frag_*.txt` files, so a partial run did the OCR work and threw it away. Images must be files, because `pdftoppm` and `tesseract` are separate processes. Resumable runs (a JSON cache of results) are possible later, but not needed yet. |
| 23 | 2026-10-15 | **Every removal by the noise filter is recorded**, including collapsed blank lines (decision 28), in `<note>.removed.json` (spread, 1-based line number in the unfiltered text, the line). `run` replaces the record; `filter` appends a run. 2026-11-25: entries also carry `by`, `rule` and `score`; line numbers are the permanent ones in `lines.json`, or the pre-filter ones if that file is missing or stale. | The vault design excludes noise at assembly, non-destructively, so Layer 4 can recover wrong removals. Without a record there's nothing to recover from (architecture gap 1). JSON, because Layer 4 will read it. |
| 24 | 2026-10-22 | **Tool failures are exceptions inside a spread, data outside it.** The tool helpers raise (`ToolError`, or `CalledProcessError` from `run(cmd, check=True)`), and `process_page` catches them once and returns `SpreadResult(success=False, error=…)`. `run()` raises only when the caller opts in with `check=True`. Refines 21. | A bare flag hid which command failed and why, and checking the result after every command was noise. Catching inside `process_page` keeps 21's guarantee that one bad page never aborts the run. An opt-in `check` keeps the other callers of `run()` (`page_size`, `pdf_page_count`) from turning into uncaught tracebacks. |
| 25 | 2026-10-26 | **Edit distance comes from `rapidfuzz`; the metric's definitions are ours** (`metrics.py`). Whitespace is collapsed before comparing; case and punctuation count; CER/WER = `Levenshtein.distance` ÷ gold length (strings for CER, word lists for WER); an empty gold is an error, not a score. Totals pool edits and lengths across spreads. | Levenshtein is a solved problem, and `rapidfuzz` is C++ and typed (2.5 ms vs. 8 s in pure Python on a 5,000-char spread). `jiwer` was rejected: its own text transforms would hide the normalisation decision. Pooling weighs each spread by its length instead of averaging rates. |
| 26 | 2026-10-28 | **Evaluation results are recorded in a committed `docs/evaluation.md`**: the method, the gold rules, the sample, and one dated section per run, added on top and never edited. The gold text and labels stay local (`data/gold/`, gitignored). | The Month 2 plan asks for the result in the repo, and `review.md` is gitignored. Dated, unedited sections keep the history, so a later change can be compared with the baseline. The scans are copyrighted, so only the method and the numbers are committed. |
| 27 | 2026-10-28 | **`hypothesis` is a dev dependency for property tests**, used where an invariant matters more than examples: the noise filter's removal record (`cleanup_note`) now, `validate_response` (M2-7) next. Not for the edit distance, which comes from `rapidfuzz` (decision 25). | Generated inputs plus shrinking test claims such as "non-destructive" and "nothing unvalidated reaches a note" across inputs nobody thought of, and report the smallest failing case. Dev-only, so it adds nothing at runtime. |
| 28 | 2026-10-29 | **Blank lines aren't noise.** `cleanup_note` removes only noise lines and keeps every blank line. Collapsing a run of empty lines to one is a separate step (`collapse_blank_runs`), on by default; `--no-remove-blank-lines` turns it off. Collapsed blanks go into the removal record like noise, numbered in the unfiltered text. | Blank lines are layout, not OCR junk. Folded into the filter, the collapse dropped lines without a record, so decision 23 was quietly false; the M2-9 reconstruction property found it. Recording the collapse is what protects the book's structure; the flag is only an escape hatch to keep the raw layout in the note itself. |
| 29 | 2026-11-02 | **Layer 3 returns lines, not a string: the `OcrLine` model** (M2-1, gap 2). `ocr_tsv` becomes the tesseract adapter. A line holds its words, and each word keeps only its text, box and confidence. A line's text and confidence are computed from its words: the confidence is the minimum over word tokens, with punctuation-only tokens kept in a separate bucket. The box is our own small type in pixels of the book-page image. Each line carries a paragraph number, renumbered by the adapter per page side. Hyphen stitching and paragraph breaks move to `to_markdown`. These are frozen dataclasses, and `SpreadResult.left`/`right` become tuples of lines. | Confidence (for the trust score that picks the LLM's input) and position (for roles) are lost once the text is a string. Tesseract's ids and numbering stay in the adapter so the engine can be swapped (Thin-Layer). Printed lines are kept as they are, because stitching is a judgement: the current rule turns `self-` + `referential` into `selfreferential`. The minimum flags one bad word, and punctuation tokens are kept out of it because a TOC leader dot scores 0. Box units (pixels vs page fractions) wait for the first rule that reads position (M2-4). Dataclasses follow decision 20. The note text must not change. |
| 30 | 2026-11-04 | **A punctuation-only token is any token made entirely of Unicode punctuation, whatever its length** (`OcrWord.is_punctuation`). `.`, `...` and `--` stay out of a line's score; a symbol such as `\|` (Unicode `Sm`) still counts as a word token. | Decision 29 says punctuation-only tokens are kept out of the minimum, and a length-1 check would have let a `...` leader lower a line's score. Not tested on real data: no multi-character punctuation token appears in the 4 saved samples. Revisit when the trust score first selects lines for the LLM, because a garbled token like `.,'` is also skipped, which could make a bad line look more trusted. |
| 31 | 2026-11-05 | **The LLM evaluator starts with the removed lines**: it judges each entry in `<note>.removed.json`, writes a report and never the note. Other inputs, such as low-confidence lines, come later. | The input already exists, and the harness's removal labels can score the answers, so the pilot needs nothing new upstream. |
| 32 | 2026-11-05 | **The first LLM runs use a local model on a desktop GPU** (16GB), reached over the local network through an OpenAI-compatible endpoint. The server, model and client are chosen when the evaluator is built (M2-8). **2026-11-16: the real run may also use a cloud model.** | No per-token cost, and the copyrighted scan text stays on our own machines. A smaller model also gives the validator real failures to catch. The standard endpoint keeps a cloud model a configuration change. 2026-11-16: the book isn't secret, and the cloud accounts are paid ones. |
| 33 | 2026-11-10 | **LLM requests always use the server's JSON mode, and the gate (`validate_response`) takes the reply as it is**: no fence unwrapping, so a ```` ``` ```` fence or any text around the JSON is rejected as unparseable. | Of 6 real replies (DeepSeek, Gemini and local qwen3:14b, each with and without JSON mode), only Gemini without JSON mode wrapped its answer in a fence. JSON mode gave bare JSON from all three, and better verdicts from qwen. A lenient parser would also accept malformed output we haven't seen yet. |
| 34 | 2026-11-16 | **The LLM evaluator never stops a run on one batch.** A batch that fails comes back as a `Rejected` value. When no reply arrived at all, it gets a generic `RejectionKind.NO_REPLY` with `raw=""` and a message giving the error type, the attempt count and any response text. Both generic kinds can be split into more specific ones later. **Only network failures are retried**: connection errors, timeouts, HTTP 429 and 5xx. Any other 4xx is not retried and becomes a generic `RejectionKind.HTTP_ERROR` with the status in the message. Any LLM answer is final, including an unparseable one. **Concurrency is configurable**, with defaults of 5 requests for a cloud model and 2 for the local one. | The gate already returns `Rejected` as a value (decision 33), so the report can count every failure the same way. A network failure may succeed on a second try, but the same prompt is likely to get the same kind of answer, and a bad key or bad request fails the same way every time. A local GPU serves 1–2 requests at once; cloud APIs allow more within their rate limits. |
| 35 | 2026-11-16 | **`httpx` is the evaluator's HTTP client**, used directly against the OpenAI-compatible chat-completions endpoint, with no provider SDK. | The evaluator is async, and the stdlib `urllib` blocks the event loop, so it would need a thread per request. One plain client works for Gemini, DeepSeek and the local Ollama server alike (decision 32), and the evaluator keeps control of timeouts and retries (decision 34). |
| 36 | 2026-11-24, revised 2026-11-25 | **`run` also writes `<note>.lines.json`: every line of the unfiltered note**, with a permanent line number, spread, text, score and status (`kept` or `filtered`, by what and which rule). Filtering marks a line and never drops it; the note shows the kept lines. A hyphen-stitched line takes the lowest score of the lines it joins. If the note was edited, the file is stale and is left alone. **Kept-line triage (M3-1)** selects lines with score < 40 or letter share < 0.6. The LLM judges each one `noise`, `keep` or `review`, with 2 lines of context on each side. Known noise from `removed.json` is mixed in as decoys, only from filter rules with no known hit on real text (2026-11-27, KT-1: rule 4 removed real table-of-contents entries). Pass: recall up from 47.1% on spreads 5, 16, 41, no real line judged `noise`, and no decoy judged `keep`. | Deleting lines shifted the numbers and could lose a score. Permanent numbers let every later step refer to the same line, and a removal can be undone. The note keeps no scores, and re-running OCR inside triage would repeat ~6 minutes of work. On the gold spreads this rule selects 16 of the 18 noise lines the filter missed, plus about 1 real line in 8. Context makes a real line with one misread word easy to recognize. |
| 37 | 2026-11-30 | **`ocr-pipeline audit` runs the kept-line triage as a LangGraph graph.** `select` cuts the batches; one `Send` task per batch judges it (5 at once); a `route` node sends the run (with `Command(goto=…)`) to `apply` (any `noise`), `review` (any `review`), both, or straight to `report`. Every `noise` verdict is applied automatically for now (revisit in M3-3); `review` lines are listed; a batch the gate rejects is listed and skipped. State is checkpointed after every step in `data/work/audit.sqlite`; the printed run id is the `thread_id`, and `--resume <id>` continues a run. `--from-run <report>` replays a saved `llm-eval --kept` run with no LLM call. | A run that stops resumes without paying for finished batches again (a failed batch task re-runs alone), and M3-3's human step (`interrupt`) needs the same checkpoints. `--from-run` makes the acceptance check free and exact. The state holds the input path and the small data; `lines.json` stays on disk, and the audited files' paths follow from the input's. |
| 38 | 2026-11-30, revised 2026-12-07 | **`audit` writes separate files and never edits its input**: `<note>.audited.md`, `.audited.lines.json`, `.audited.removed.json`, plus `.audited.run.json`. Since M3-3 (decision 40) `report` writes the run file on every run: run id, settings, the path of the full LLM report, each answer next to the model's verdict and reason, and the `fix` lines. A removal is recorded with `by="human"` (M3-2: `by="llm"`) and `rule=None`; the `lines.json` schema doesn't change. Decoys are never applied. A run that removes nothing deletes an earlier run's audited note, `lines.json` and `removed.json`, so the files next to the run file always come from the same run. | Non-destructive (decision 36, K-j): the input note, `lines.json` and `removed.json` stay byte-identical, so `eval` can score the note before and after, and any wrong removal can be undone. Without the deletion, `eval` on `<note>.audited.md` could score an older run than the run file describes (AU-7). |
| 39 | 2026-11-30, revised 2026-12-08 | **V1 scope ends with Month 3; layout roles, an `OcrEngine` interface and comparing engines move to V2.** V1: tesseract OCR, the text noise filter, `lines.json`, the LLM triage and `audit` with human review (M3-3). **2026-12-08: V1 also gets a per-book config file** (book metadata, noise phrase lists, gold paths, book pages per scanned page: 1 or 2), **and is measured on a second book and with the noise rules switched off** (tesseract + LLM only). V1 is published when those runs are recorded, a little after Month 3. | Finish and publish one measured version (recall 47.1% → 94.1%, precision 100%, CER 3.8% → 1.3% on the gold spreads) before starting the larger layout work. None of the three is on the Month 3 checklist, so the cut costs this month nothing. 2026-12-08: numbers from one book, with rules written for that book, don't show that the pipeline generalises; a second book and a no-rules run show how much comes from the rules and how much from the LLM. The per-book template was parked in V2; a second book needs it. |
| 40 | 2026-12-04, revised 2026-12-07 | **`audit` asks a person before removing anything (M3-3).** The person sees every `review` and every `noise` line (decoys never), with 2 lines of context, its spread and line number, and the model's verdict and reason, one `interrupt` per line in the terminal; Ctrl-C any time, `--resume <id>` asks the next unanswered line. Answers: `remove`, `keep` or `fix` (real text with OCR damage: kept as is, listed in the run file). They go in the State (`reviewed`: each line paired with its answer); `apply` runs after the asking, only when some answer is `remove` (otherwise `review` goes straight to `report`), and removes only those lines, recorded `by="human"`, `rule=None`. A `keep` or `fix` line stays `kept` with `by=None`; the run file keeps every answer next to the model's verdict and reason. With nothing to ask, the run goes straight to `report`. Replaces decision 37's automatic `noise` removal. | The real run had 0 `review` verdicts, and at least 3 of 68 `noise` verdicts were real text (headings and a line of prose), so automatic removal lost text. A person on every removal keeps precision at 100% outside the gold spreads, and the answers become labels for a later calibration. `by` keeps meaning "who removed the line". |
| 41 | 2026-12-08, revised 2026-12-09 | **A per-book config (TOML) holds the book's metadata, `gold_dir` and every noise rule** (G1; M2-5 moved into V1). Each of the 8 rules is a table with its own typed values (patterns, word lists, thresholds) and `enabled`, and a comment saying what it catches. Layers: the packaged default (`default_book.toml`: generic values only, no book's heads; rule 5's list is empty) → a book file (`config/<book>.toml`, `--book`), which overrides only what it sets → flags, which override both. Exception: head lists (rule 4 `phrases`, rule 5 `heads`) and `--extra-heads` merge. Rule names and order stay in code; unknown keys or rules, bad regexes and a non-boolean `enabled` fail at load time. A book without `gold_dir` has no gold metrics (not `data/gold`). Only `config/example.toml` (the generated sample book that the tests and `check.sh` use) is committed; real book files are gitignored. A too-broad pattern in a user's file is the user's call; the default has none. `ocr-pipeline config --book <file>` prints every rule in effect. **2026-12-09 (G1a):** `pages_per_scan` (1 or 2, default 1; `--pages-per-scan` overrides) says whether a scanned page is one book page, OCR'd whole into `left` with `right` empty, or a spread cut into halves; both keep `## Spread N` headings, and the note header says which. A run warns once when the PDF pages' shape (after rotation) disagrees: landscape with 1, portrait with 2. | A second book needs its own heads and gold, and some rules can be wrong for a book (`short_fragment` on poetry, rule 4 on TOC entries, NF-8). Rules as data let a book see and switch them; with all rules off, the same code path gives the tesseract + LLM-only run (G3). TOML is read by the standard library (`tomllib`); M2-5 had said YAML. Tests run against a made-up book, so no real book's text is in the repo. Verified: replaying the 6,864 stored Maturana lines with `config/maturana.toml` marks the same 397 lines with the same rules. |

---

## Open design questions

- **V2: who fixes `fix` lines, and how a decided-but-kept line is recorded** (from decision 40). A later step corrects lines answered `fix`, by an LLM or a person (undecided), checked by CER on gold. Then `lines.json` may need to mark who decided a kept line (today `by` is `None` on every kept line). Also V2: calibrating the model so real-but-unsure lines come back as `review`, so a person no longer reads every `noise`.
- Schema for the per-book template YAML. Where do `NOISE_HEAD_PHRASES` and
  `NOISE_RUNNING_HEADS` live once more than one book exists?
- Multi-language books (e.g. the Spanish poem in Maturana). OCR side:
  tesseract takes several languages at once (`--lang eng+spa`), which
  fixed every Spanish misread on the one page tried (2026-10-19); its
  effect on the English text needs the evaluation harness. Word-check
  side, for the future audit layer: (a) one merged word list per book
  (its languages plus a glossary of terms and names), or (b) a language
  per block, set in the template or detected. Leaning (a) first; (b)
  only if measurement shows (a) letting misreads through.
- Measuring structure (decided in direction 2026-10-27, not built): score each
  block by its **role and purpose**, not its geometry. A TOC is checked per
  entry (label, level, page number), verse keeps its line breaks, and CER
  stays for prose, with a per-role option to skip it. The labels files
  already carry role notes (`blocks`). Becomes a decision when it's built.
- When `ocr.py` grows, split it along the four-layer architecture
  (`layer1_image`, `layer2_layout`, `layer3_ocr`).
