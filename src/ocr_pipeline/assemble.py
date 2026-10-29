"""Assemble per-spread OCR results into one Markdown note with frontmatter,
and keep a record of every line the noise filter removed."""

import datetime
import json
import re
from pathlib import Path

from ocr_pipeline.config import PipelineConfig
from ocr_pipeline.models import SpreadResult
from ocr_pipeline.noise_filter import filter_note


def make_header(config: PipelineConfig) -> str:
    today = datetime.date.today().isoformat()
    title = config.title or config.pdf.stem
    lines = ["---"]
    if title:
        lines.append(f"title: {title}")
    if config.author:
        lines.append(f"author: {config.author}")
    lines.append("tags:")
    lines.append("  - book")
    lines.append("  - ocr")
    if config.source:
        lines.append(f"source: {config.source}")
    lines.append(
        f"ocr: tesseract ({config.lang}, {config.dpi} DPI, spreads split "
        "left/right, noise-filtered)"
    )
    lines.append(f"ocr-date: {today}")
    lines.append("---\n")
    if title:
        lines.append(f"# {title}\n")
    if config.author:
        lines.append(f"*{config.author}*\n")
    lines.append(
        "*Machine-OCR of a scanned copy. Each PDF page holds two book\n"
        "pages, read left-then-right; the `## Spread N` headings map to\n"
        "the source PDF pages. Running heads and page numbers are stripped\n"
        "automatically; expect residual OCR noise — verify quotations\n"
        "against the original before citing.*\n"
    )
    return "\n".join(lines)


# One removed line: the spread it came from (None before the first spread
# heading), its line number in the unfiltered text, and the line itself.
RemovedLine = dict[str, int | str | None]

_SPREAD_HEADING = re.compile(r"^## Spread (\d+)$")


def assemble_note(
    config: PipelineConfig, ocr_results: dict[int, SpreadResult]
) -> tuple[str, list[RemovedLine]]:
    """Join the header (unless --no-header) and every spread in page order,
    then noise-filter (and collapse blank runs unless
    --no-remove-blank-lines). Returns the note and the record of removed lines."""
    parts = [] if config.no_header else [make_header(config)]
    for p in sorted(ocr_results):
        parts.append(ocr_results[p].to_markdown())
    draft = "\n".join(parts)
    note, removed = filter_note(
        draft, config.extra_heads, remove_blank_lines=config.remove_blank_lines
    )
    return note, removal_record(draft, removed)


def removal_record(text: str, removed: list[tuple[int, str]]) -> list[RemovedLine]:
    """Attach to each removed (lineno, line) the spread it came from: the
    nearest `## Spread N` heading above it in the unfiltered text."""
    spread_at: dict[int, int | None] = {}
    spread: int | None = None
    for lineno, line in enumerate(text.split("\n"), 1):
        m = _SPREAD_HEADING.match(line)
        if m:
            spread = int(m.group(1))
        spread_at[lineno] = spread
    return [{"spread": spread_at[n], "line": n, "text": s} for n, s in removed]


def record_path(note: Path) -> Path:
    """`Books/My Book.md` -> `Books/My Book.removed.json`."""
    return note.with_name(f"{note.stem}.removed.json")


def write_removal_record(
    note: Path, command: str, removed: list[RemovedLine], *, append: bool
) -> Path:
    """Save the removed lines next to the note, as one entry in `runs`.

    `run` writes a fresh note, so it replaces the record (append=False).
    `filter` cleans an existing note again, so it adds an entry and keeps the
    earlier ones (append=True). Line numbers refer to the text *before* that
    entry's filtering.
    """
    path = record_path(note)
    runs: list[object] = []
    if append and path.exists():
        runs = json.loads(path.read_text())["runs"]
    runs.append(
        {
            "command": command,
            "date": datetime.datetime.now().isoformat(timespec="seconds"),
            "removed": removed,
        }
    )
    record = {"note": note.name, "runs": runs}
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    return path
