"""Assemble per-spread OCR results into one Markdown note with frontmatter,
keep a record of every line the noise filter removed, and keep each kept
OCR line's score (the `.lines.json` sidecar)."""

import datetime
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from ocr_pipeline.config import PipelineConfig
from ocr_pipeline.models import OcrLine, SpreadResult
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


# One kept OCR line in the note: its spread, its line number in the note,
# its score (OcrLine.score; None when it has no word tokens) and its text.
LineScore = dict[str, int | float | str | None]


@dataclass(frozen=True)
class _DraftLine:
    """One line of the unfiltered note. `ocr` is False for the header, spread
    headings and blank lines; only OCR lines go into the sidecar."""

    text: str
    spread: int | None = None
    ocr: bool = False
    score: float | None = None


def _lowest(a: float | None, b: float | None) -> float | None:
    return b if a is None else a if b is None else min(a, b)


def _side_lines(lines: tuple[OcrLine, ...], spread: int) -> list[_DraftLine]:
    """The lines `_render_side` prints for one page side, with scores. A
    hyphen-stitched line gets the lowest score of the OCR lines it joins."""
    out: list[_DraftLine] = []
    for i, (_, group) in enumerate(groupby(lines, key=lambda line: line.paragraph)):
        if i:
            out.append(_DraftLine("", spread))
        para: list[_DraftLine] = []
        for line in group:
            if para and para[-1].text.endswith("-"):
                last = para[-1]
                para[-1] = _DraftLine(
                    last.text[:-1] + line.text,
                    spread,
                    True,
                    _lowest(last.score, line.score),
                )
            else:
                para.append(_DraftLine(line.text, spread, True, line.score))
        out += para
    if not out:
        out.append(_DraftLine("", spread))
    return out + [_DraftLine("", spread)]


def _spread_lines(result: SpreadResult) -> list[_DraftLine]:
    """`result.to_markdown()` split into lines, with each OCR line's score."""
    markdown = result.to_markdown().split("\n")
    if not result.success:
        return [_DraftLine(t, result.page) for t in markdown]
    heading = [_DraftLine(t, result.page) for t in ("", f"## Spread {result.page}", "")]
    lines = (
        heading
        + _side_lines(result.left, result.page)
        + _side_lines(result.right, result.page)
    )
    if [line.text for line in lines] != markdown:
        raise RuntimeError(
            f"spread {result.page}: scored lines don't match the rendered "
            "Markdown (did SpreadResult.to_markdown change?)"
        )
    return lines


def line_scores(
    draft: Sequence[_DraftLine], removed: Iterable[tuple[int, str]]
) -> list[LineScore]:
    """Number the draft lines that survive filtering as the note numbers them,
    and keep the OCR lines among them."""
    gone = {n for n, _ in removed}
    kept = [line for n, line in enumerate(draft, 1) if n not in gone]
    return [
        {"spread": line.spread, "line": n, "score": line.score, "text": line.text}
        for n, line in enumerate(kept, 1)
        if line.ocr and line.text.strip()
    ]


def assemble_note(
    config: PipelineConfig, ocr_results: dict[int, SpreadResult]
) -> tuple[str, list[RemovedLine], list[LineScore]]:
    """Join the header (unless --no-header) and every spread in page order,
    then noise-filter (and collapse blank runs unless
    --no-remove-blank-lines). Returns the note, the record of removed lines
    and the score of every kept OCR line."""
    parts = [] if config.no_header else [make_header(config)]
    draft_lines = [_DraftLine(t) for t in "\n".join(parts).split("\n")] if parts else []
    for p in sorted(ocr_results):
        parts.append(ocr_results[p].to_markdown())
        draft_lines += _spread_lines(ocr_results[p])
    draft = "\n".join(parts)
    note, removed = filter_note(
        draft, config.extra_heads, remove_blank_lines=config.remove_blank_lines
    )
    return note, removal_record(draft, removed), line_scores(draft_lines, removed)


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


def lines_path(note: Path) -> Path:
    """`Books/My Book.md` -> `Books/My Book.lines.json`."""
    return note.with_name(f"{note.stem}.lines.json")


def write_line_scores(note: Path, lines: list[LineScore]) -> Path:
    """Save the kept OCR lines' scores next to the note (replacing any)."""
    path = lines_path(note)
    record = {"note": note.name, "lines": lines}
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    return path


def renumber_line_scores(
    lines: list[LineScore], removed: Iterable[tuple[int, str]]
) -> list[LineScore]:
    """After `filter` removes lines from a note, drop their entries and
    shift the rest to their new line numbers."""
    gone = sorted(n for n, _ in removed)
    out: list[LineScore] = []
    shift = 0
    for entry in sorted(lines, key=lambda e: int(e["line"] or 0)):
        n = int(entry["line"] or 0)
        while shift < len(gone) and gone[shift] < n:
            shift += 1
        if shift < len(gone) and gone[shift] == n:
            continue
        out.append({**entry, "line": n - shift})
    return out


class StaleLineScores(ValueError):
    """The sidecar no longer matches its note (edited by hand, or re-OCR'd)."""


def read_line_scores(note: Path) -> list[LineScore]:
    """Load the sidecar and check every entry's text against the note's line,
    so a hand-edited note can't pair scores with the wrong lines."""
    path = lines_path(note)
    lines: list[LineScore] = json.loads(path.read_text())["lines"]
    text = note.read_text().split("\n")
    for entry in lines:
        n = int(entry["line"] or 0)
        if not 0 < n <= len(text) or text[n - 1] != entry["text"]:
            got = repr(text[n - 1]) if 0 < n <= len(text) else "no such line"
            raise StaleLineScores(
                f"{path.name}: line {n} should be {entry['text']!r}, "
                f"the note has {got}; re-run `ocr-pipeline run`"
            )
    return lines
