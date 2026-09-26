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
uv run ocr-pipeline book.pdf "out/My Book.md" data/work/ \
    --title "My Book" --author "Someone" --source "scanned copy" --lang eng

uv run ocr-pipeline --filter-only note.md --dry-run   # preview filter
uv run ocr-pipeline --filter-only note.md             # clean in place
```

`uv run python -m ocr_pipeline ...` works too.

Test corpus: *Autopoiesis and Cognition* by Maturana & Varela.

## Layout

```text
src/ocr_pipeline/
├── __init__.py       package marker
├── __main__.py       `python -m ocr_pipeline`
├── cli.py            argparse + orchestration (thread pool over pages)
├── config.py         PipelineConfig          ← Layer 1, empty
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

---

## Progress

### Month 1 definition of done

- [ ] **Code artifact:** the pipeline passes `mypy --strict` and uses
  Pydantic/dataclass models instead of loose structures
- [ ] **Execution artifact:** full book scan produces a clean Markdown note with
  frontmatter
- [ ] **Knowledge artifact:** Obsidian note *"Deterministic vs. LLM Boundaries in
  Document Pipelines"*
- [ ] **Workload check:** stayed within 2–3 h/day

### Baseline (2026-09-26, after restructure)

- `mypy --strict`: **39 errors in 6 files**. They're nearly all missing
  annotations: `ocr.py` 12, `tools.py` 10, `cli.py` 7, `noise_filter.py` 5,
  `assemble.py` 4, `__main__.py` 1.
- `ruff check`: **24 findings**. 19 are `UP031` (`%`-formatting → f-strings);
  the rest are unclosed `open()` calls, an unused loop variable and a few
  small simplifications.
- The `argparse.Namespace` is passed around as a loose config bag
  (`process_page(args, ...)`, `make_header(args)`, `assemble_note(args, ...)`).
- There is no domain model for a spread or its OCR result. Fragments are
  written straight to disk as strings.
- The script uses `ThreadPoolExecutor`. Keep it: the CPU work runs in
  `tesseract` and `pdftoppm` subprocesses, which don't hold the GIL.

### Log

| Date       | Layer | What |
| ---------- | ----- | ---- |
| 2026-09-26 | 2     | Scaffolding: `pyproject.toml` (uv, mypy strict, ruff, pytest), `.gitignore`, README, `.python-version` (3.13) |
| 2026-09-26 | 2     | Restructured into the `src/ocr_pipeline/` package with an `ocr-pipeline` console script and hatchling build. The original script moved to `legacy/`. Output is byte-identical to the legacy script (full OCR and `--filter-only`), checked on a generated sample PDF. Only behaviour change: the tool check now runs from the CLI instead of at import time, so `--filter-only` no longer needs tesseract installed. |
| 2026-09-26 | 2     | README: added the Decisions table. `CLAUDE.md`: Claude now offers to update the README after major changes and asks first. |

---

## Next steps

**Layer 1 (you write it, Claude reviews)**

1. [ ] `PipelineConfig` in `config.py` to replace the `argparse.Namespace`.
   Decide between Pydantic and a dataclass using your rule: external input or
   internal state? Consider validation for `dpi`, `psm`, `workers`, and
   `start <= end`.
2. [ ] `SpreadResult` in `models.py` for what `process_page` produces (page
   number, left/right text, failure state) instead of writing raw strings to
   disk.
3. [ ] Annotate the core functions: `ocr_tsv`, `is_noise_line`, `_caps_garble`,
   `cleanup_note`.
4. [ ] Fix the mypy error in `cli.py:101–102`
   (`"Future[Any]" has no attribute "write"`). Work out *why* it happens
   (hint: Python scoping rules and loop variables).

**Layer 2 (Claude writes it)**

- [ ] Annotate the remaining helper functions once the models exist.
- [ ] Test fixtures: sample tesseract TSV output, plus noise and not-noise lines
  for `is_noise_line`. Add `"tests"` to mypy `files` once tests exist.
- [ ] Clean up ruff findings (f-strings, `with open(...)`).
- [ ] Remove dead parameters: `tool(*homebrew_roots)` and
  `cleanup_note(report=...)`. Renumber the noise rules in `is_noise_line`
  (they currently go 1–5, 8, 6, 7).
- [ ] Add `pydantic-settings` (runtime config) and `rich` (progress bar) when
  they're first needed, via `uv add`.

**Open design questions** (from *Python Project Structure & Decisions*)

- Schema for the per-book template YAML. Where do `NOISE_HEAD_PHRASES` and
  `NOISE_RUNNING_HEADS` live once more than one book exists?
- When `ocr.py` grows, split it along the four-layer architecture
  (`layer1_image`, `layer2_layout`, `layer3_ocr`).

**Later / reading still open**

- *Fluent Python* ch. 2–3; Karpathy tokenizer video; `tiktoken` notebook
  (feeds the Theme B note).
