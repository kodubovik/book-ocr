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
  ocr-pipeline run --book config/my-book.toml "Books/My Book.md" /tmp/ocr_work
                                          # PDF, title, noise rules… from the book file

Other modes:
  ocr-pipeline config --book config/my-book.toml   # every rule in effect
  ocr-pipeline filter note.md --dry-run   # preview
  ocr-pipeline filter note.md             # clean in place
  ocr-pipeline eval note.md --book config/my-book.toml   # gold from the book file
  ocr-pipeline eval note.md data/gold/my-book/   # or a gold folder: score
                                                  # against hand-corrected gold
  ocr-pipeline llm-eval note.md --provider deepseek --limit 2
  ocr-pipeline llm-eval note.md --provider deepseek --kept
                                          # a model judges the removed lines
  ocr-pipeline audit note.md --provider deepseek   # judge kept lines, ask, apply
  ocr-pipeline audit --resume <run id>             # ask the remaining lines
"""

import argparse
import asyncio
import contextlib
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

import httpx
import pydantic

from ocr_pipeline.assemble import (
    StaleLines,
    assemble_note,
    lines_path,
    mark_cleaned,
    mark_filtered,
    read_lines,
    removal_record,
    render,
    with_details,
    write_lines,
    write_removal_record,
)
from ocr_pipeline.book import BookConfig, load_book, to_toml
from ocr_pipeline.config import (
    AuditConfig,
    EvalConfig,
    FilterOnlyConfig,
    LlmEvalConfig,
    PipelineConfig,
)
from ocr_pipeline.evaluate import evaluate, format_report
from ocr_pipeline.graph.run import audit, run_settings
from ocr_pipeline.llm.client import Messages, UsageLog, api_key, make_call, providers
from ocr_pipeline.llm.evaluator import AnswerModel, evaluate_all
from ocr_pipeline.llm.kept import (
    build_kept_batches,
    build_kept_messages,
    build_kept_report,
    format_kept_summary,
    load_gold,
    select_suspects,
)
from ocr_pipeline.llm.models import GateResult, KeptAnswer, RemovedAnswer
from ocr_pipeline.llm.report import (
    build_report,
    format_summary,
    format_usage,
    load_gold_labels,
    write_report,
)
from ocr_pipeline.llm.request import (
    L,
    build_batches,
    build_messages,
    load_removed_lines,
)
from ocr_pipeline.models import SpreadResult
from ocr_pipeline.noise_filter import clean_lines, filter_note
from ocr_pipeline.ocr import process_page, shape_warning
from ocr_pipeline.tools import ToolError, check_tools, pdf_page_count, pdf_page_sizes

BasePipelineConfig = TypeVar("BasePipelineConfig", bound=pydantic.BaseModel)


def main() -> None:
    ap = _prepare_args()
    args = ap.parse_args()
    data = {k: v for k, v in vars(args).items() if k != "command" and v is not None}
    if args.command == "config":
        print(to_toml(_load_book(ap, data)), end="")
        return
    data = _with_book(ap, args.command, data)
    if args.command == "run":
        _run_pipeline(_validate(ap, PipelineConfig, data))
    elif args.command == "filter":
        _filter_pipeline(_validate(ap, FilterOnlyConfig, data))
    elif args.command == "eval":
        _eval_pipeline(_validate(ap, EvalConfig, data))
    elif args.command == "llm-eval":
        _llm_eval_pipeline(_validate(ap, LlmEvalConfig, data))
    elif args.command == "audit":
        _audit_pipeline(_validate(ap, AuditConfig, data))


def _prepare_args() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="OCR a spread-scanned book PDF into a Markdown note.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    config_cmd = sub.add_parser(
        "config", help="print the merged book config: every noise rule in effect"
    )
    _add_book(config_cmd)
    config_cmd.add_argument(
        "--extra-heads", help="comma-separated extra running-head phrases to strip"
    )

    run_pipeline = sub.add_parser("run", help="run pipeline")
    run_pipeline.add_argument(
        "pdf",
        nargs="?",
        help="source PDF; default: the book file's `pdf`",
    )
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
    run_pipeline.add_argument(
        "--pages-per-scan",
        type=int,
        choices=[1, 2],
        help="book pages on one PDF page: 1, or 2 = a spread cut into left/right"
        " halves (default: the book file's, else 1)",
    )
    run_pipeline.add_argument("--workers", type=int)
    run_pipeline.add_argument(
        "--no-header",
        action="store_true",
        help="write only the spreads, without frontmatter and title block",
    )
    _add_book(run_pipeline)
    run_pipeline.add_argument(
        "--extra-heads",
        help="comma-separated extra running-head phrases to strip"
        " (added to the book file's)",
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
    _add_book(filter_pipeline)
    filter_pipeline.add_argument(
        "--extra-heads",
        help="comma-separated extra running-head phrases to strip"
        " (added to the book file's)",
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
        "gold_dir",
        nargs="?",
        help="directory with spread_NNN.md (+ .labels.json) files;"
        " default: the book file's `gold_dir`",
    )
    eval_pipeline.add_argument(
        "--full-noise-from",
        metavar="LINES_JSON",
        help="a rules run's .lines.json: the lines its filter removed on the gold"
        " spreads count as noise too (to score a run with the rules off)",
    )
    _add_book(eval_pipeline)

    llm_eval = sub.add_parser(
        "llm-eval",
        help="have a model judge the note's removed or suspicious kept lines"
        " (a report only)",
    )
    llm_eval.add_argument("note", help="note written by `run` (with .removed.json)")
    llm_eval.add_argument(
        "--provider", required=True, choices=["gemini", "deepseek", "local"]
    )
    llm_eval.add_argument("--model", help="override the provider's default model")
    llm_eval.add_argument(
        "--concurrency", type=int, help="requests at once (default: 5 cloud, 2 local)"
    )
    llm_eval.add_argument(
        "--timeout", dest="timeout_s", type=float, help="seconds per attempt"
    )
    llm_eval.add_argument("--batch-size", type=int, help="removed lines per batch")
    llm_eval.add_argument("--decoys-per-batch", type=int, help="default: 3")
    llm_eval.add_argument("--seed", type=int, help="batching and decoy seed")
    llm_eval.add_argument(
        "--kept",
        action="store_true",
        default=None,
        help="judge suspicious kept lines (from .lines.json) instead of removed ones",
    )
    llm_eval.add_argument("--limit", type=int, help="only the first N batches")
    llm_eval.add_argument(
        "--full-noise-from",
        metavar="LINES_JSON",
        help="with --kept: a rules run's .lines.json, as for `eval`",
    )
    llm_eval.add_argument(
        "--gold-dir",
        help="gold labels (default: the book file's gold_dir, else no gold metrics)",
    )
    _add_book(llm_eval)
    llm_eval.add_argument(
        "--out-dir", help="where the report goes (default: data/work/llm_runs)"
    )

    audit_cmd = sub.add_parser(
        "audit",
        help="judge the note's suspicious kept lines, ask a person about each"
        " `noise` and `review` line, and remove the ones answered `remove` in"
        " new <note>.audited.* files",
    )
    audit_cmd.add_argument("note", nargs="?", help="note written by `run`")
    audit_cmd.add_argument("--provider", choices=["gemini", "deepseek", "local"])
    audit_cmd.add_argument("--model", help="override the provider's default model")
    audit_cmd.add_argument("--concurrency", type=int, help="batches at once")
    audit_cmd.add_argument(
        "--timeout", dest="timeout_s", type=float, help="seconds per attempt"
    )
    audit_cmd.add_argument("--batch-size", type=int, help="suspect lines per batch")
    audit_cmd.add_argument("--decoys-per-batch", type=int, help="default: 3")
    audit_cmd.add_argument("--seed", type=int, help="batching and decoy seed")
    audit_cmd.add_argument("--limit", type=int, help="only the first N batches")
    audit_cmd.add_argument(
        "--gold-dir",
        help="gold labels (default: the book file's gold_dir, else no gold metrics)",
    )
    _add_book(audit_cmd)
    audit_cmd.add_argument(
        "--out-dir", help="where the LLM report goes (default: data/work/llm_runs)"
    )
    audit_cmd.add_argument(
        "--from-run", help="replay an `llm-eval --kept` report: no model call"
    )
    audit_cmd.add_argument(
        "--resume", metavar="RUN_ID", help="continue a run (asks the next question)"
    )
    audit_cmd.add_argument(
        "--checkpoints", help="SQLite file (default: data/work/audit.sqlite)"
    )
    return ap


def _add_book(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--book",
        help="book config (TOML): metadata, gold_dir and noise rules on top of"
        " the default; flags override it, --extra-heads adds to it",
    )


# book-file fields `run` takes when the flag isn't given
_RUN_FIELDS = (
    "pdf",
    "title",
    "author",
    "source",
    "lang",
    "start",
    "end",
    "dpi",
    "psm",
    "pages_per_scan",
)


def _load_book(ap: argparse.ArgumentParser, data: dict[str, Any]) -> BookConfig:
    """The book config from --book and --extra-heads (both taken out of
    `data`); the default alone without --book."""
    path = data.pop("book", None)
    extra = data.pop("extra_heads", None)
    try:
        return load_book(
            Path(path) if path else None, extra.split(",") if extra else ()
        )
    except (OSError, ValueError) as e:
        ap.error(f"book config {path or '(default)'}: {e}")


def _with_book(
    ap: argparse.ArgumentParser, command: str, data: dict[str, Any]
) -> dict[str, Any]:
    """`data` (the flags) with the book file's values under it: flags win.
    `run` and `filter` get the rules; the gold commands get `gold_dir`."""
    has_book = data.get("book") is not None
    book = _load_book(ap, data)
    out = dict(data)
    if command in ("run", "filter"):
        out["rules"] = book.rules
    if command == "run":
        for field in _RUN_FIELDS:
            value = getattr(book, field)
            if value is not None:
                out.setdefault(field, value)
    if has_book and command in ("llm-eval", "audit"):
        out.setdefault("gold_dir", book.gold_dir)  # None: the book has no gold
    if has_book and command == "eval" and book.gold_dir is not None:
        out.setdefault("gold_dir", book.gold_dir)
    if command == "eval" and out.get("gold_dir") is None:
        ap.error("eval needs gold: pass --book <file> with gold_dir, or a gold folder")
    return out


def _run_pipeline(config: PipelineConfig) -> None:
    check_tools()

    config.temp_work_dir.mkdir(parents=True, exist_ok=True)

    # Always count pages. Stop processing if PDF is corrupted
    count_pages = _get_page_count(config.pdf)
    n_pages = config.total_pages or count_pages
    start = config.start
    end = config.end or n_pages
    with contextlib.suppress(subprocess.CalledProcessError, ValueError):
        sizes = pdf_page_sizes(config.pdf, start, min(end, count_pages))
        if warning := shape_warning(sizes, config.pages_per_scan):
            print(f"warning: {warning}", file=sys.stderr)
    ocr_results: dict[int, SpreadResult] = {}
    with ThreadPoolExecutor(max_workers=config.workers) as ex:
        futures = [ex.submit(process_page, config, p) for p in range(start, end + 1)]
        for f in futures:
            result = f.result()
            ocr_results[result.page] = result

    note, removed, records = assemble_note(config, ocr_results)
    config.out_file.write_text(note)
    record = write_removal_record(config.out_file, "run", removed, append=False)
    lines_file = write_lines(config.out_file, records)
    failed = sum(1 for r in ocr_results.values() if not r.success)
    failed_msg = f" ({failed} failed to process)" if failed else ""
    print(f"done pages {start}..{end} of {n_pages}{failed_msg} -> {config.out_file}")
    print(f"removed {len(removed)} lines, listed in {record}")
    cleaned = sum("clean" in r for r in records)
    if cleaned:
        print(f"cut dot leaders out of {cleaned} lines (rule dot_leaders)")
    print(f"every line, with its status and score, in {lines_file}")


def _filter_pipeline(config: FilterOnlyConfig) -> None:
    text = config.file.read_text()
    clean, removed = filter_note(
        text, config.rules, remove_blank_lines=config.remove_blank_lines
    )
    if config.dry_run:
        print(f"would remove {len(removed)} lines:")
        for n, s in removed:
            print(f"  {n:5d}  {s!r}")
    else:
        entries = with_details(removal_record(text, removed), config.rules)
        records = None
        if lines_path(config.file).exists():
            try:
                records, entries = mark_filtered(
                    read_lines(config.file), removed, config.rules
                )
            except StaleLines as e:
                print(f"warning: {e}. Left it unchanged", file=sys.stderr)
        if records is not None:
            # from the OCR text in .lines.json, so a re-run gives the same note
            records, cleaned = mark_cleaned(records, config.rules)
            clean = render(records)
        else:
            clean, cleaned = clean_lines(clean, config.rules)
        config.file.write_text(clean)
        if records is not None:
            write_lines(config.file, records)
        record = write_removal_record(config.file, "filter", entries, append=True)
        print(
            f"filtered {config.file}: removed {len(removed)} lines, listed in {record}"
        )
        if cleaned:
            print(f"dot leaders cut out of {cleaned} lines (rule dot_leaders)")


def _eval_pipeline(config: EvalConfig) -> None:
    try:
        scores = evaluate(config.note, config.gold_dir, config.full_noise_from)
    except ValueError as e:
        sys.exit(f"gold error: {e}")
    print(format_report(scores))


def _llm_eval_pipeline(config: LlmEvalConfig) -> None:
    provider = providers()[config.provider]
    model = config.model or provider.model
    try:
        key = api_key(provider)
    except KeyError as e:
        sys.exit(f"{e.args[0]}. See 'LLM API keys' in README.md.")
    concurrency = config.concurrency or provider.concurrency
    timeout_s = config.timeout_s or provider.timeout_s
    usage = UsageLog()
    settings = {
        "provider": config.provider,
        "model": model,
        "note": str(config.note),
        "kept": config.kept,
        "concurrency": concurrency,
        "timeout_s": timeout_s,
        "batch_size": config.batch_size,
        "decoys_per_batch": config.decoys_per_batch,
        "seed": config.seed,
        "limit": config.limit,
    }

    def start(n: int) -> None:
        print(
            f"{config.provider} {model}: {n} batches,"
            f" {concurrency} at once, {timeout_s:g}s per attempt"
        )

    async def run(
        batches: list[list[L]],
        messages: Callable[[list[L]], Messages],
        answer: AnswerModel,
    ) -> list[GateResult]:
        # no httpx timeout: the evaluator's asyncio.timeout is the one that counts
        async with httpx.AsyncClient(timeout=None) as client:
            call = make_call(
                client, provider.url, model, key, messages=messages, usage=usage
            )
            return await evaluate_all(
                batches, call, concurrency, timeout_s=timeout_s, answer=answer
            )

    if config.kept:
        try:
            records = read_lines(config.note)
        except FileNotFoundError:
            sys.exit(f"no {lines_path(config.note).name}: run `ocr-pipeline run` first")
        except StaleLines as e:
            sys.exit(str(e))
        try:
            kept_batches = build_kept_batches(
                select_suspects(records),
                records,
                batch_size=config.batch_size,
                decoys_per_batch=config.decoys_per_batch,
                seed=config.seed,
            )[: config.limit]
        except ValueError as e:
            sys.exit(str(e))
        start(len(kept_batches))
        results = asyncio.run(run(kept_batches, build_kept_messages, KeptAnswer))
        report = build_kept_report(
            kept_batches,
            results,
            records,
            load_gold(config.gold_dir, config.full_noise_from),
            settings,
            usage,
        )
        summary = format_kept_summary(report["summary"])
        name = f"kept-{config.provider}-{model}"
    else:
        batches = build_batches(
            load_removed_lines(config.note),
            config.note.read_text(),
            batch_size=config.batch_size,
            decoys_per_batch=config.decoys_per_batch,
            seed=config.seed,
        )[: config.limit]
        start(len(batches))
        results = asyncio.run(run(batches, build_messages, RemovedAnswer))
        gold = load_gold_labels(config.gold_dir)
        report = build_report(batches, results, gold, settings, usage)
        summary = format_summary(report["summary"])
        name = f"{config.provider}-{model}"
    path = write_report(report, config.out_dir, name)
    print(summary)
    print(format_usage(report["usage"]))
    print(f"report: {path}")


def _audit_pipeline(config: AuditConfig) -> None:
    settings = None
    if config.resume is None:
        assert config.note is not None
        settings = run_settings(
            config.note,
            provider=config.provider,
            model=config.model,
            concurrency=config.concurrency,
            timeout_s=config.timeout_s,
            batch_size=config.batch_size,
            decoys_per_batch=config.decoys_per_batch,
            seed=config.seed,
            limit=config.limit,
            gold_dir=config.gold_dir,
            out_dir=config.out_dir,
            from_run=config.from_run,
        )
    try:
        asyncio.run(audit(config.checkpoints, settings=settings, resume=config.resume))
    except KeyError as e:
        sys.exit(f"{e.args[0]}. See 'LLM API keys' in README.md.")
    except FileNotFoundError as e:
        sys.exit(f"{e.filename}: not found; run `ocr-pipeline run` first")
    except (StaleLines, ValueError) as e:
        sys.exit(str(e))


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
    except subprocess.CalledProcessError:
        # the tools were checked at start-up, so pdfinfo ran and rejected the
        # file; its own message is already on screen under CMD FAILED
        sys.exit(f"cannot read {path} as a PDF (pdfinfo failed, details above)")
    except ToolError as e:
        sys.exit(str(e))
