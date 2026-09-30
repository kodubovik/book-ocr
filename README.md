# ocr-pipeline

Deterministic OCR pipeline: scanned PDFs → clean Markdown notes with YAML
frontmatter. The first use case is spread-scanned books, with two book pages
per PDF page.

How the book case works: render each PDF page at 300 DPI with `pdftoppm` →
split it into left and right halves → run `tesseract` in TSV mode → rebuild
paragraphs → write a Markdown fragment per spread → assemble one note → strip
running heads, page numbers and gutter junk.

This is also the Month 1 learning project from the AI Transformation plan.
See `CLAUDE.md` for how the work is split between hand-written code (Layer 1)
and AI-generated code (Layer 2). The structural decisions follow the Obsidian
note *Python Project Structure & Decisions*.

This README holds architecture and key decisions only. Day-to-day tracking
(review findings, next steps, baseline numbers, log) lives in the gitignored
local file `review.md`.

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
uv run pytest                # tests (none yet)
```

## Usage

```sh
uv run ocr-pipeline run book.pdf "out/My Book" data/work/ \
    --title "My Book" --author "Someone" --source "scanned copy" --lang eng

uv run ocr-pipeline filter note.md --dry-run   # preview filter
uv run ocr-pipeline filter note.md             # clean in place
```

The output file gets the `--format` extension (`.md`) appended unless its
name already ends in it: `My Book` → `My Book.md`, `note.txt` → `note.txt.md`.

`uv run python -m ocr_pipeline ...` works too.

Test corpus: *Autopoiesis and Cognition* by Maturana & Varela.

## Layout

```text
src/ocr_pipeline/
├── __init__.py       package marker
├── __main__.py       `python -m ocr_pipeline`
├── cli.py            argparse subcommands (run / filter) + orchestration
├── config.py         PipelineConfig, FilterOnlyConfig (Pydantic)
├── models.py         shared domain types     ← Layer 1, empty
├── tools.py          tesseract/poppler discovery, subprocess helpers
├── ocr.py            render + split a spread, tesseract TSV → paragraphs
├── noise_filter.py   running-head / page-number / junk rules
├── assemble.py       frontmatter + fragments → one note
└── py.typed          ships type info (PEP 561)
legacy/
└── ocr-book-pipeline.py   original single-file script, kept for reference
tests/                     (empty)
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
| 8 | 2026-09-26 | **`cli.py` only orchestrates.** Note assembly moved into `assemble.assemble_note()`. | Module-per-responsibility (structure note, decision 3). It's also the future home for `list[SpreadResult] → str`. |
| 9 | 2026-09-26 | **Keep `ThreadPoolExecutor`**, not `ProcessPoolExecutor` | The heavy work runs in `tesseract` and `pdftoppm` subprocesses, which don't hold the GIL. Threads are cheaper and enough. |
| 10 | 2026-09-26 | **Add dependencies only when first used**: `pydantic-settings` and `rich` wait | The lockfile reflects what the code actually imports |
| 11 | 2026-09-26 | **Tooling:** mypy `strict` with the pydantic plugin; ruff rules `E F I UP B SIM`; pytest | Matches the structure note's decision 7 (the Composer-ecosystem equivalents) |
| 12 | 2026-09-26 | **The `Future` scoping bug in `cli.py` is left in on purpose** | It's a Layer 1 exercise, so it's for you to diagnose, not for Claude to fix |
| 13 | 2026-09-28 | **Pydantic, not dataclasses, for config.** Models are `frozen=True`, `extra="forbid"` | Config is external input (CLI now, YAML or env later), so it needs validation at the boundary. Frozen because it's shared across worker threads. `forbid` catches typos in field names. |
| 14 | 2026-09-28 | **Subcommands `run` and `filter`**, one model each (`PipelineConfig`, `FilterOnlyConfig`), with a shared `_BaseConfig` for `extra_heads` | Avoids one model full of fields that are `None` in one mode. Replaces the `--filter-only FILE` flag. |
| 15 | 2026-09-28 | **The model is the single source of defaults.** argparse options have no defaults, and `None` values are dropped before `model_validate` | The model can be built the same way from YAML or tests. There's no drift between argparse and model defaults. |
| 16 | 2026-09-28 | **Paths are normalised in the model** with the `ResolvedPath = Annotated[Path, AfterValidator(...)]` type (`expanduser().resolve()`) | Downstream code always gets absolute paths. Replaces the `os.path.abspath` mutations, which frozen models don't allow. |
| 17 | 2026-09-28 | **`out_file` policy: append the format extension unless the name already ends in it** (case-insensitive); never replace | Never loses part of a name (`Vol. 2` → `Vol. 2.md`, not `Vol.md`), is deterministic, and needs no "real extension?" guessing. Cost: `note.txt` → `note.txt.md`. |
| 18 | 2026-09-28 | **`total_pages` and `end` hold what the user asked for** (`int \| None`). The actual range is resolved at runtime after `pdfinfo`. The `start <= end` check runs only when `end` is given. | Config holds input, not state the program computes later |
| 19 | 2026-09-28 | **`title` defaults to the PDF's stem** through a `ValidationInfo` field validator (`validate_default=True`) | The config always holds the final title, so downstream code reads `config.title` |

---

## Open design questions

- Schema for the per-book template YAML. Where do `NOISE_HEAD_PHRASES` and
  `NOISE_RUNNING_HEADS` live once more than one book exists?
- When `ocr.py` grows, split it along the four-layer architecture
  (`layer1_image`, `layer2_layout`, `layer3_ocr`).
