"""Command-line entry point: OCR a spread-scanned book PDF into a single
Markdown note.

Each PDF page holds two book pages (left/right, scanned as a spread).
Pipeline per page:
  render at 300 DPI -> split left/right halves with pdftoppm
  -> tesseract each half (TSV mode) -> paragraph-aware text
  -> per-page markdown fragment -> assemble one note
  -> automatically strip running heads / page numbers / gutter junk.

Example:
  ocr-pipeline book.pdf "Books/My Book.md" /tmp/ocr_work \
      --title "My Book" --author "Someone" \
      --source "scanned copy, 1972 edition" --lang eng

Other modes:
  ocr-pipeline --filter-only note.md --dry-run   # preview
  ocr-pipeline --filter-only note.md             # clean in place
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

import pydantic

from ocr_pipeline.assemble import assemble_note
from ocr_pipeline.config import BaseConfig, FilterOnlyConfig, PipelineConfig
from ocr_pipeline.noise_filter import cleanup_note
from ocr_pipeline.ocr import process_page
from ocr_pipeline.tools import check_tools, pdf_page_count
from ocr_pipeline.models import SpreadResult

BasePipelineConfig = TypeVar("BasePipelineConfig", bound=BaseConfig)


def main() -> None:
    ap = _prepare_args()
    args = ap.parse_args()
    data = {k: v for k, v in vars(args).items() if k != "command" and v is not None}
    if args.command == "run":
        _run_pipeline(_validate(ap, PipelineConfig, data))
    elif args.command == "filter":
        _filter_pipeline(_validate(ap, FilterOnlyConfig, data))


def _prepare_args() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="OCR a spread-scanned book PDF into a Markdown note.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = ap.add_subparsers(dest="command", required=True)

    run_pipeline = sub.add_parser("run", help="run pipeline")
    run_pipeline.add_argument("pdf", help="source PDF (each page = 2 book pages)")
    run_pipeline.add_argument(
        "out_file",
        help="destination file path, can include extension. If extension does not match out_format, append out_format extension",
    )
    run_pipeline.add_argument(
        "temp_work_dir", help="temp working dir (created if missing)"
    )
    run_pipeline.add_argument(
        "--total-pages", type=int, help="total pages (default: detect via pdfinfo)"
    )
    run_pipeline.add_argument("--start", type=int)
    run_pipeline.add_argument("--end", type=int, help="defaults to --pages")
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
        help="skip frontmatter/title in assembled output",
    )
    run_pipeline.add_argument(
        "--extra-heads", help="comma-separated extra running-head phrases to strip"
    )

    filter_pipeline = sub.add_parser("filter", help="run pipeline")
    filter_pipeline.add_argument("file", help="file to filter")
    filter_pipeline.add_argument(
        "--extra-heads", help="comma-separated extra running-head phrases to strip"
    )
    filter_pipeline.add_argument(
        "--dry-run",
        action="store_true",
        help="with filter: only report what would change",
    )
    return ap


def _run_pipeline(config: PipelineConfig) -> None:
    check_tools()

    config.temp_work_dir.mkdir(parents=True, exist_ok=True)

    n_pages = config.total_pages or pdf_page_count(config.pdf) or 1
    start = config.start
    end = config.end or n_pages
    orc_results: dict[int, SpreadResult] = {}
    with ThreadPoolExecutor(max_workers=config.workers) as ex:
        futures = [
            ex.submit(
                process_page,
                config,
                p,
                config.temp_work_dir / f"frag_{p:03d}.txt",
            )
            for p in range(start, end + 1)
        ]
        for f in futures:
            result = f.result()
            orc_results[result.page] = result

    if start == 1 and end == n_pages and not config.no_header:
        body = assemble_note(config, n_pages, orc_results)
        with open(config.out_file, "w") as out_file:
            out_file.write(body)
    print("done pages %d..%d of %d -> %s" % (start, end, n_pages, config.out_file))


def _filter_pipeline(config: FilterOnlyConfig) -> None:
    text = open(config.file).read()
    clean, removed = cleanup_note(text, config.extra_heads)
    if config.dry_run:
        print("would remove %d lines:" % len(removed))
        for n, s in removed:
            print("  %5d  %r" % (n, s))
    else:
        open(config.file, "w").write(clean)
        print("filtered %s: removed %d lines" % (config.file, len(removed)))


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
