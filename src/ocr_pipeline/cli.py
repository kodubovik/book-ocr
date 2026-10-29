"""Command-line entry point: OCR a spread-scanned book PDF into a single
Markdown note.

Each PDF page holds two book pages (left/right, scanned as a spread).
Pipeline per page:
  render at 300 DPI -> split left/right halves with pdftoppm
  -> tesseract each half (TSV mode) -> paragraph-aware text
  -> one SpreadResult per page -> assemble one note
  -> automatically strip running heads / page numbers / gutter junk.

Example:
  ocr-pipeline run book.pdf "Books/My Book.md" /tmp/ocr_work \
      --title "My Book" --author "Someone" \
      --source "scanned copy, 1972 edition" --lang eng

Other modes:
  ocr-pipeline filter note.md --dry-run   # preview
  ocr-pipeline filter note.md             # clean in place
  ocr-pipeline eval note.md data/gold/    # score against hand-corrected gold
"""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

import pydantic

from ocr_pipeline.assemble import assemble_note, removal_record, write_removal_record
from ocr_pipeline.config import EvalConfig, FilterOnlyConfig, PipelineConfig
from ocr_pipeline.evaluate import evaluate, format_report
from ocr_pipeline.models import SpreadResult
from ocr_pipeline.noise_filter import filter_note
from ocr_pipeline.ocr import process_page
from ocr_pipeline.tools import ToolError, check_tools, pdf_page_count

BasePipelineConfig = TypeVar("BasePipelineConfig", bound=pydantic.BaseModel)


def main() -> None:
    ap = _prepare_args()
    args = ap.parse_args()
    data = {k: v for k, v in vars(args).items() if k != "command" and v is not None}
    if args.command == "run":
        _run_pipeline(_validate(ap, PipelineConfig, data))
    elif args.command == "filter":
        _filter_pipeline(_validate(ap, FilterOnlyConfig, data))
    elif args.command == "eval":
        _eval_pipeline(_validate(ap, EvalConfig, data))


def _prepare_args() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="OCR a spread-scanned book PDF into a Markdown note.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    run_pipeline = sub.add_parser("run", help="run pipeline")
    run_pipeline.add_argument("pdf", help="source PDF (each page = 2 book pages)")
    run_pipeline.add_argument(
        "out_file",
        help="destination file; the --format extension is appended if missing",
    )
    run_pipeline.add_argument(
        "temp_work_dir", help="temp working dir (created if missing)"
    )
    run_pipeline.add_argument(
        "--total-pages", type=int, help="total pages (default: detect via pdfinfo)"
    )
    run_pipeline.add_argument("--start", type=int, help="first page (default: 1)")
    run_pipeline.add_argument(
        "--end", type=int, help="last page (default: the last page of the PDF)"
    )
    run_pipeline.add_argument(
        "--format", dest="out_format", choices=["md"], help="destination file format"
    )
    run_pipeline.add_argument("--lang", help="tesseract language code")
    run_pipeline.add_argument("--title", help="book title (frontmatter)")
    run_pipeline.add_argument(
        "--author",
    )
    run_pipeline.add_argument("--source", help="provenance line")
    run_pipeline.add_argument("--dpi", type=int)
    run_pipeline.add_argument("--psm", type=int, help="tesseract page mode")
    run_pipeline.add_argument("--workers", type=int)
    run_pipeline.add_argument(
        "--no-header",
        action="store_true",
        help="write only the spreads, without frontmatter and title block",
    )
    run_pipeline.add_argument(
        "--extra-heads", help="comma-separated extra running-head phrases to strip"
    )
    run_pipeline.add_argument(
        "--remove-blank-lines",
        action=argparse.BooleanOptionalAction,
        help="shrink each run of empty lines to one, recorded like noise (default: on)",
    )

    filter_pipeline = sub.add_parser(
        "filter", help="strip OCR noise from an existing note"
    )
    filter_pipeline.add_argument("file", help="file to filter")
    filter_pipeline.add_argument(
        "--extra-heads", help="comma-separated extra running-head phrases to strip"
    )
    filter_pipeline.add_argument(
        "--remove-blank-lines",
        action=argparse.BooleanOptionalAction,
        help="shrink each run of empty lines to one, recorded like noise (default: on)",
    )
    filter_pipeline.add_argument(
        "--dry-run",
        action="store_true",
        help="only report what would change",
    )

    eval_pipeline = sub.add_parser(
        "eval", help="score a note against hand-corrected gold spreads"
    )
    eval_pipeline.add_argument("note", help="note written by `run`")
    eval_pipeline.add_argument(
        "gold_dir", help="directory with spread_NNN.md (+ .labels.json) files"
    )
    return ap


def _run_pipeline(config: PipelineConfig) -> None:
    check_tools()

    config.temp_work_dir.mkdir(parents=True, exist_ok=True)

    # Always count pages. Stop processing if PDF is corrupted
    count_pages = _get_page_count(config.pdf)
    n_pages = config.total_pages or count_pages
    start = config.start
    end = config.end or n_pages
    ocr_results: dict[int, SpreadResult] = {}
    with ThreadPoolExecutor(max_workers=config.workers) as ex:
        futures = [ex.submit(process_page, config, p) for p in range(start, end + 1)]
        for f in futures:
            result = f.result()
            ocr_results[result.page] = result

    note, removed = assemble_note(config, ocr_results)
    config.out_file.write_text(note)
    record = write_removal_record(config.out_file, "run", removed, append=False)
    failed = sum(1 for r in ocr_results.values() if not r.success)
    failed_msg = f" ({failed} failed to process)" if failed else ""
    print(f"done pages {start}..{end} of {n_pages}{failed_msg} -> {config.out_file}")
    print(f"removed {len(removed)} lines, listed in {record}")


def _filter_pipeline(config: FilterOnlyConfig) -> None:
    text = config.file.read_text()
    clean, removed = filter_note(
        text, config.extra_heads, remove_blank_lines=config.remove_blank_lines
    )
    if config.dry_run:
        print(f"would remove {len(removed)} lines:")
        for n, s in removed:
            print(f"  {n:5d}  {s!r}")
    else:
        config.file.write_text(clean)
        record = write_removal_record(
            config.file, "filter", removal_record(text, removed), append=True
        )
        print(
            f"filtered {config.file}: removed {len(removed)} lines, listed in {record}"
        )


def _eval_pipeline(config: EvalConfig) -> None:
    try:
        scores = evaluate(config.note, config.gold_dir)
    except ValueError as e:
        sys.exit(f"gold error: {e}")
    print(format_report(scores))


def _validate(
    ap: argparse.ArgumentParser,
    model: type[BasePipelineConfig],
    data: dict[str, Any | None],
) -> BasePipelineConfig:
    try:
        config = model.model_validate(data)
    except pydantic.ValidationError as e:
        ap.error(str(e))
    return config


def _get_page_count(path: Path) -> int:
    try:
        return pdf_page_count(path)
    except subprocess.CalledProcessError as e:
        sys.exit(f"missing tool: {e.stderr} (brew install tesseract poppler)")
    except ToolError as e:
        sys.exit(str(e))
