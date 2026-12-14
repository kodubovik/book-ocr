# Book OCR Pipeline

[![check](https://github.com/kodubovik/book-ocr/actions/workflows/check.yml/badge.svg)](https://github.com/kodubovik/book-ocr/actions/workflows/check.yml)

An OCR pipeline for scanned books with an LLM review step: PDF scans → clean
Markdown notes with YAML frontmatter. The package and command are
`ocr-pipeline`.

## Goal

Turn your own scanned books, including two-page spreads, into Markdown text
you can read, search and quote from in a personal notes vault, and be able
to check that text line by line. A generic OCR tool gives you text with
running heads, page numbers and garble mixed in, and no record of what was
changed. This pipeline removes that noise, records why each line went, and
scores the result against hand-corrected pages. It's a precision tool for
one book at a time, with a person in the loop. It isn't meant for bulk
digitisation or for born-digital PDFs, which have real text to begin with.

**Built:** spread splitting, OCR with tesseract, per-book noise rules, an
LLM pass over suspicious lines with human approval that can stop and
resume, and an evaluation harness (CER/WER, removal precision and recall).

**Planned:** correcting misread words in kept lines, a better choice of
which lines the model sees, two-column pages, layout-aware noise removal,
image clean-up, and a comparison of OCR engines. See
[Not built yet](#not-built-yet--possible-next-steps).

## How it works

The pipeline runs in four steps. Deterministic rules remove the noise
they can be sure of; a model (DeepSeek, Gemini or a local one) judges the
lines that still look suspicious; a person approves every removal. Each
model answer is validated against a typed schema, and every step is scored
against hand-corrected gold pages.

1. **OCR:** render each PDF page with `pdftoppm` (and split a two-page
   spread into halves), run `tesseract` in TSV mode, rebuild paragraphs,
   assemble one note.
2. **Rules:** remove running heads, page numbers and OCR junk with per-book
   rules. Every line is kept in a side file with its OCR score and status,
   so any removal can be checked and undone.
3. **LLM triage (`audit`):** send the kept lines that look suspicious (low
   OCR score, few letters) to a model in batches, with known noise mixed in
   to check it; the model judges each line `noise`, `keep` or `review`.
4. **Human review:** a person answers each line the model calls `noise` or
   `review` (`remove`, `keep` or `fix`); only `remove` lines leave the
   note. The run is checkpointed (LangGraph + SQLite), so it can stop and
   resume.

On the first test book, the LLM step raised noise recall on the gold pages
from 47% (rules alone) to 94%, at 100% precision.

- **[Architecture](docs/architecture.md)**: pipeline, modules, noise rules,
  LLM boundary, the `audit` graph.
- **[Evaluation](docs/evaluation.md)**: method, gold rules and results on
  three books, and rules vs model on the first.

## Setup

Needs Python 3.11+ (uv installs it if missing), Tesseract 5 and Poppler.
Tested on macOS and Ubuntu 24.04.

```sh
brew install tesseract poppler                     # macOS
sudo apt install tesseract-ocr poppler-utils       # Ubuntu / Debian
curl -LsSf https://astral.sh/uv/install.sh | sh    # uv
```

```sh
uv sync          # create .venv, install the package (editable) + dev tools
./check.sh       # ruff, mypy, pytest, a smoke run, the sample book vs gold
```

`./check.sh` exits non-zero and names the failing step; `--no-smoke` skips
the real-tool runs. `uv run pytest` alone needs no tesseract or poppler
(OCR is stubbed). `./check-ubuntu.sh` runs the same check on a clean
Ubuntu in Docker, from a fresh clone of the current commit.

### LLM API keys

Only `llm-eval` and `audit` call a model; `run`, `filter` and `eval` need no
key. The key is read from an environment variable when the command starts.
There is no config file or `.env` loading.

| `--provider` | Variable | Default model | Where to get it |
| ------------ | -------- | ------------- | --------------- |
| `deepseek` | `DEEPSEEK_API_KEY` | `deepseek-chat` | [DeepSeek platform](https://platform.deepseek.com/api_keys) |
| `gemini` | `GEMINI_API_KEY` | `gemini-3.8-flash` | [Google AI Studio](https://aistudio.google.com/apikey) |
| `local` | `LOCAL_LLM_URL` (no key) | `qwen3:14b` | The base URL of an Ollama server; default `http://localhost:11434` |

Set the variable in the shell you run the command from:

```sh
export DEEPSEEK_API_KEY=sk-...        # this terminal session only
uv run ocr-pipeline audit note.md --provider deepseek
```

or for one command only:

```sh
DEEPSEEK_API_KEY=sk-... uv run ocr-pipeline audit note.md --provider deepseek
```

To keep it across sessions without writing the key into a file, store it
in the system keychain once and read it from your shell profile.

**macOS (Keychain):**

```sh
# store once; -w last makes it prompt for the key, so it stays out of shell history
security add-generic-password -a "$USER" -s DEEPSEEK_API_KEY -w
```

then add to `~/.zshrc` and open a new terminal:

```sh
export DEEPSEEK_API_KEY="$(security find-generic-password -a "$USER" -s DEEPSEEK_API_KEY -w 2>/dev/null)"
```

**Linux (Secret Service, e.g. GNOME Keyring; `sudo apt install libsecret-tools`):**

```sh
secret-tool store --label="DeepSeek API key" service DEEPSEEK_API_KEY   # prompts for the key
```

then add to `~/.bashrc`:

```sh
export DEEPSEEK_API_KEY="$(secret-tool lookup service DEEPSEEK_API_KEY 2>/dev/null)"
```

Use the same lines with `GEMINI_API_KEY` for Gemini. To change a key, store
it again (on macOS add `-U` to update the existing entry). Don't put keys in
the book config or anywhere in the repository.

For a local model, start Ollama and pull the model first
(`ollama pull qwen3:14b`); set `LOCAL_LLM_URL` only if the server isn't on
this machine, e.g. `export LOCAL_LLM_URL=http://192.168.1.20:11434`.
`--model` overrides the default model for any provider.

If the variable is missing, the command stops before any call with
`DEEPSEEK_API_KEY is not set. See 'LLM API keys' in README.md.`

## Quick start: the sample book

Three public-domain pages of a NASA chronology, with their book config and
hand-corrected gold, are in [`samples/sp-4004/`](samples/sp-4004/). No API
key or PDF of your own needed:

```sh
mkdir -p out
uv run ocr-pipeline run --book samples/sp-4004/book.toml out/sample data/work/
uv run ocr-pipeline eval out/sample.md --book samples/sp-4004/book.toml
```

Expected: CER 0.7%, WER 2.7%, noise precision and recall 100% (tesseract 5;
another version may differ slightly in CER and WER). `./check.sh` runs this too.

## Usage

```sh
# OCR a book: metadata, rules and gold folder from its config file
uv run ocr-pipeline run --book config/my-book.toml "out/My Book" data/work/
# or with flags only
uv run ocr-pipeline run book.pdf "out/My Book" data/work/ \
    --title "My Book" --author "Someone" --lang eng --pages-per-scan 2
uv run ocr-pipeline run book.pdf part.md data/work/ --start 10 --end 20   # page range

uv run ocr-pipeline config --book config/my-book.toml   # every rule in effect
uv run ocr-pipeline filter note.md --dry-run            # preview the filter
uv run ocr-pipeline filter note.md --book config/my-book.toml   # re-filter

uv run ocr-pipeline eval note.md --book config/my-book.toml     # score against gold
uv run ocr-pipeline llm-eval note.md --provider deepseek --kept # a model judges suspicious lines
uv run ocr-pipeline audit note.md --provider deepseek           # judge, ask a person, apply
uv run ocr-pipeline audit --resume <run id>                     # continue a stopped run
```

`config/example.toml` shows the book config format. Copy it to
`config/<book>.toml`; real book files are gitignored.

### Output files

| File | Contents |
| ---- | -------- |
| `<note>.md` | The note: frontmatter, then `## Spread N` per scanned page |
| `<note>.lines.json` | Every line of the unfiltered note: permanent number, page, OCR text, score, status (`kept` / `filtered`) and what filtered it |
| `<note>.removed.json` | Every removed line, per run, with the rule that removed it |
| `<note>.audited.*` | `audit`'s result: the note, its lines and removals, and a run file with every answer. The input files are never changed |

`audit` sends the suspicious kept lines (low OCR score or few letters) to a
model, asks a person about every line the model calls `noise` or `review`
(`remove`, `keep` or `fix`), and removes only the lines answered `remove`. It is
checkpointed after every step and answer, so `Ctrl-C` and `--resume` are
safe.

## Layout

```text
src/ocr_pipeline/
├── cli.py              subcommands: run, config, filter, eval, llm-eval, audit
├── config.py           one validated settings model per command (Pydantic)
├── book.py             per-book config: default → book file → flags
├── default_book.toml   the default noise rules, each with a comment
├── models.py           SpreadResult, OcrLine: engine-neutral OCR results
├── tools.py            tesseract/poppler discovery, subprocess helpers
├── ocr.py              render and split a page, tesseract TSV → OcrLines
├── noise_filter.py     the noise rules
├── assemble.py         pages → note, lines.json, removed.json
├── metrics.py          CER/WER (edit distance from rapidfuzz)
├── evaluate.py         the evaluation harness
├── llm/                requests, client, validation gate, evaluator, reports
└── graph/              the audit graph (LangGraph): state, nodes, checkpoints
config/example.toml     book config for the generated sample book
samples/sp-4004/        three public-domain pages, their book config and gold
docs/                   architecture and evaluation
tests/                  unit and property tests (pytest, hypothesis)
check.sh                lint, types, tests, a smoke run, the sample book vs gold
check-ubuntu.sh         the same check on a clean Ubuntu in Docker
```

## Key decisions

| Decision | Why |
| -------- | --- |
| **Rules first, LLM second.** Deterministic rules clean the text; code picks which lines a model sees and checks every answer | The output can be judged line by line, and a model's mistake can't reach the note unchecked |
| **Nothing is deleted.** Every line keeps a permanent number in `lines.json`; removals are marked and recorded with the rule that made them | Any step can be measured and undone; later steps refer to the same line |
| **Per-book config, rules as data** (TOML): every rule has its values and `enabled`; the default holds only generic values | Books differ (running heads, tables, poetry); a book can see and switch each rule without code changes |
| **A person approves every removal in `audit`** | Outside the gold pages the model called some real text noise (headings, a prose line) |
| **The LLM gate never raises.** Replies go through a typed answer model; a bad or missing reply is a `Rejected` value; only network failures are retried | One bad batch never stops a run, and every failure is counted the same way |
| **JSON mode, strict parsing, no fence unwrapping** | In tests with three providers, JSON mode gave bare JSON from all of them; a lenient parser would accept malformed output |
| **`httpx` against the OpenAI-compatible endpoint, no provider SDK** | One async client for DeepSeek, Gemini and a local Ollama model, with our own timeouts and retries |
| **LangGraph with SQLite checkpoints for `audit`** | A run can stop mid-review and resume without paying for finished model calls again |
| **A failed page is data, not an exception** | One unreadable page doesn't abort a 700-page run; the note marks it |
| **Pydantic at boundaries, frozen dataclasses inside** | Config and model answers are external input and need validation; OCR results are built by our own code |
| **Our own metric definitions, `rapidfuzz` for edit distance** | Normalisation is a decision we want visible; the edit distance is a solved problem (C++, fast) |
| **uv, src layout, mypy strict, ruff, hypothesis** | Reproducible environment, no accidental imports, invariants tested on generated inputs |

## Known limits

- Measured on few gold pages (3 or 4 per book, three books), so the numbers
  show the direction, not a precise rate.
- Each book's running heads are listed in its config, read off its own
  pages; the results show what a book config can do, not how the rules do
  on an unseen book.
- No OCR correction yet: misread words in kept lines stay as read.
- The LLM triage has been measured on one book; on table-heavy books the
  suspicious-line selection picks too many lines.
- One OCR engine (Tesseract), English text, one column per page.

Details: [Evaluation → Limits](docs/evaluation.md#limits).

## Not built yet / possible next steps

No dates: these are directions, roughly in order of value.

- Spelling and OCR correction of kept lines (required; first in V2)
- Better suspect selection for the LLM pass (today it flags too many lines on some books)
- Two-column pages (e.g. indexes)
- Any OpenAI-compatible LLM endpoint, configured without code changes (today: DeepSeek, Gemini, a local Ollama model)
- Layout roles from OCR boxes (head band, body, footnotes) instead of text rules
- Image clean-up before OCR (deskew, crop, denoise)
- Correcting lines a person marks `fix`
- Other OCR engines and an engine comparison
- Multi-language books (e.g. `--lang eng+spa`), measured on gold

## Licence

Code: [MIT](LICENSE). The sample scans in `samples/` are a US government
work in the public domain.
