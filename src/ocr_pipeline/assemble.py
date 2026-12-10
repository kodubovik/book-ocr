"""Assemble per-spread OCR results into one Markdown note with frontmatter,
keep a record of every line the noise filter removed, and keep every line of
the unfiltered note with its status (`.lines.json`)."""

import datetime
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from ocr_pipeline.book import Rules, default_rules
from ocr_pipeline.config import PipelineConfig
from ocr_pipeline.models import OcrLine, SpreadResult
from ocr_pipeline.noise_filter import clean_line, filter_note, noise_rule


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
    split = (
        "spreads split left/right"
        if config.pages_per_scan == 2
        else "one page per scan"
    )
    lines.append(
        f"ocr: tesseract ({config.lang}, {config.dpi} DPI, {split}, noise-filtered)"
    )
    lines.append(f"ocr-date: {today}")
    lines.append("---\n")
    if title:
        lines.append(f"# {title}\n")
    if config.author:
        lines.append(f"*{config.author}*\n")
    pages = (
        "Each PDF page holds two book\npages, read left-then-right;"
        if config.pages_per_scan == 2
        else "Each PDF page holds one book\npage;"
    )
    lines.append(
        f"*Machine-OCR of a scanned copy. {pages} the `## Spread N` headings map to\n"
        "the source PDF pages. Running heads and page numbers are stripped\n"
        "automatically; expect residual OCR noise — verify quotations\n"
        "against the original before citing.*\n"
    )
    return "\n".join(lines)


# One removed line: the spread it came from (None before the first spread
# heading), its line number in the unfiltered text, and the line itself;
# `with_details` adds what removed it and its score.
RemovedLine = dict[str, int | float | str | None]

_SPREAD_HEADING = re.compile(r"^## Spread (\d+)$")


class LineRecord(TypedDict):
    """One line of the unfiltered note. `line` is its permanent number: it
    never changes, whatever is filtered later. `ocr` is False for the header,
    spread headings and blank lines. `score` is OcrLine.score. `clean`, only
    on a kept OCR line that rule 9 (`dot_leaders`) changed, is what the note
    shows; `text` stays the OCR text."""

    line: int
    spread: int | None
    text: str
    ocr: bool
    score: float | None
    status: Literal["kept", "filtered"]
    by: str | None
    rule: str | None
    clean: NotRequired[str]


@dataclass(frozen=True)
class _DraftLine:
    """One line of the unfiltered note, before numbering."""

    text: str
    ocr: bool = False
    score: float | None = None


def _lowest(a: float | None, b: float | None) -> float | None:
    return b if a is None else a if b is None else min(a, b)


def _side_lines(lines: tuple[OcrLine, ...]) -> list[_DraftLine]:
    """The lines `_render_side` prints for one page side, with scores. A
    hyphen-stitched line gets the lowest score of the OCR lines it joins."""
    out: list[_DraftLine] = []
    for i, (_, group) in enumerate(groupby(lines, key=lambda line: line.paragraph)):
        if i:
            out.append(_DraftLine(""))
        para: list[_DraftLine] = []
        for line in group:
            if para and para[-1].text.endswith("-"):
                last = para[-1]
                para[-1] = _DraftLine(
                    last.text[:-1] + line.text,
                    True,
                    _lowest(last.score, line.score),
                )
            else:
                para.append(_DraftLine(line.text, True, line.score))
        out += para
    if not out:
        out.append(_DraftLine(""))
    return out + [_DraftLine("")]


def _spread_lines(result: SpreadResult) -> list[_DraftLine]:
    """`result.to_markdown()` split into lines, with each OCR line's score."""
    markdown = result.to_markdown().split("\n")
    if not result.success:
        return [_DraftLine(t) for t in markdown]
    heading = [_DraftLine(t) for t in ("", f"## Spread {result.page}", "")]
    lines = heading + _side_lines(result.left) + _side_lines(result.right)
    if [line.text for line in lines] != markdown:
        raise RuntimeError(
            f"spread {result.page}: scored lines don't match the rendered "
            "Markdown (did SpreadResult.to_markdown change?)"
        )
    return lines


def _spreads(lines: Iterable[str]) -> list[int | None]:
    """Each line's spread: the nearest `## Spread N` heading at or above it."""
    out: list[int | None] = []
    spread: int | None = None
    for line in lines:
        if m := _SPREAD_HEADING.match(line):
            spread = int(m.group(1))
        out.append(spread)
    return out


def _reason(text: str, rules: Rules | None) -> tuple[str, str | None]:
    """What removed a line, and by which rule. Only a collapsed blank line is
    empty: the noise rules never match one."""
    if text == "":
        return "collapse_blanks", None
    return "noise_filter", noise_rule(text.strip(), rules or default_rules())


def line_records(draft: Sequence[_DraftLine]) -> list[LineRecord]:
    """Number every line of the unfiltered note; all start as kept."""
    spreads = _spreads(line.text for line in draft)
    return [
        {
            "line": n,
            "spread": spread,
            "text": line.text,
            "ocr": line.ocr,
            "score": line.score,
            "status": "kept",
            "by": None,
            "rule": None,
        }
        for n, (line, spread) in enumerate(zip(draft, spreads, strict=True), 1)
    ]


def mark_filtered(
    records: list[LineRecord],
    removed: Iterable[tuple[int, str]],
    rules: Rules | None = None,
) -> tuple[list[LineRecord], list[RemovedLine]]:
    """Mark the lines a filter removed, instead of dropping them. `removed`
    numbers the lines of the note as it was before that filter, i.e. the
    records still kept. Returns all records, and the removal record of the
    newly marked ones, by permanent number."""
    kept = [r for r in records if r["status"] == "kept"]
    marked: dict[int, LineRecord] = {}
    for n, text in removed:
        by, rule = _reason(text, rules)
        record = kept[n - 1]
        marked[record["line"]] = {
            **record,
            "status": "filtered",
            "by": by,
            "rule": rule,
        }
    entries: list[RemovedLine] = [
        {key: r[key] for key in ("spread", "line", "text", "by", "rule", "score")}
        for r in marked.values()
    ]
    return [marked.get(r["line"], r) for r in records], entries


def mark_cleaned(
    records: list[LineRecord], rules: Rules | None = None
) -> tuple[list[LineRecord], int]:
    """Set `clean` on every kept OCR line that rule 9 (`dot_leaders`)
    changes, from its OCR `text`; drop a stale one. Returns the records and
    how many lines are cleaned."""
    rules = rules or default_rules()
    out: list[LineRecord] = []
    for r in records:
        r = {k: v for k, v in r.items() if k != "clean"}  # type: ignore[assignment]
        if r["status"] == "kept" and r["ocr"]:
            clean = clean_line(r["text"], rules)
            if clean != r["text"]:
                r["clean"] = clean
        out.append(r)
    return out, sum("clean" in r for r in out)


def shown(record: LineRecord) -> str:
    """The line as the note shows it: cleaned if rule 9 changed it."""
    return record.get("clean", record["text"])


def render(records: Iterable[LineRecord]) -> str:
    """The note: the kept lines, in order, as shown."""
    return "\n".join(shown(r) for r in records if r["status"] == "kept")


def assemble_note(
    config: PipelineConfig, ocr_results: dict[int, SpreadResult]
) -> tuple[str, list[RemovedLine], list[LineRecord]]:
    """Join the header (unless --no-header) and every spread in page order,
    then noise-filter (and collapse blank runs unless
    --no-remove-blank-lines). Returns the note, the record of removed lines
    and every line of the unfiltered note with its status."""
    parts = [] if config.no_header else [make_header(config)]
    draft_lines = [_DraftLine(t) for p in parts for t in p.split("\n")]
    for p in sorted(ocr_results):
        parts.append(ocr_results[p].to_markdown())
        draft_lines += _spread_lines(ocr_results[p])
    note, removed = filter_note(
        "\n".join(parts),
        config.rules,
        remove_blank_lines=config.remove_blank_lines,
    )
    records, entries = mark_filtered(line_records(draft_lines), removed, config.rules)
    records, _ = mark_cleaned(records, config.rules)
    return render(records), entries, records


def removal_record(text: str, removed: list[tuple[int, str]]) -> list[RemovedLine]:
    """Attach to each removed (lineno, line) the spread it came from: the
    nearest `## Spread N` heading above it in the unfiltered text."""
    spreads = _spreads(text.split("\n"))
    return [{"spread": spreads[n - 1], "line": n, "text": s} for n, s in removed]


def with_details(
    removed: list[RemovedLine], rules: Rules | None = None
) -> list[RemovedLine]:
    """Add what removed each line. For a note without a matching
    `.lines.json`, so there's no score."""
    out: list[RemovedLine] = []
    for entry in removed:
        by, rule = _reason(str(entry["text"]), rules)
        out.append({**entry, "by": by, "rule": rule, "score": None})
    return out


def record_path(note: Path) -> Path:
    """`Books/My Book.md` -> `Books/My Book.removed.json`."""
    return note.with_name(f"{note.stem}.removed.json")


def write_removal_record(
    note: Path, command: str, removed: list[RemovedLine], *, append: bool
) -> Path:
    """Save the removed lines next to the note, as one entry in `runs`.

    `run` writes a fresh note, so it replaces the record (append=False).
    `filter` cleans an existing note again, so it adds an entry and keeps the
    earlier ones (append=True). Line numbers are the permanent ones in
    `.lines.json`; without a matching one, they refer to the text *before*
    that entry's filtering.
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


def write_lines(note: Path, records: list[LineRecord]) -> Path:
    """Save every line of the unfiltered note, next to the note."""
    path = lines_path(note)
    data = {"note": note.name, "lines": records}
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return path


class StaleLines(ValueError):
    """`.lines.json` no longer gives its note (the note was edited)."""


def read_lines(note: Path) -> list[LineRecord]:
    """Load `.lines.json` and check that its kept lines are exactly the note,
    so scores and statuses can't be paired with the wrong lines."""
    path = lines_path(note)
    records: list[LineRecord] = json.loads(path.read_text())["lines"]
    want, got = render(records).split("\n"), note.read_text().split("\n")
    if want != got:
        n = next(
            (i for i, (w, g) in enumerate(zip(want, got, strict=False), 1) if w != g),
            min(len(want), len(got)) + 1,
        )
        raise StaleLines(
            f"{path.name} doesn't match {note.name} from line {n} on: the note was "
            "edited. `ocr-pipeline run` rebuilds both, but overwrites the edits"
        )
    return records
