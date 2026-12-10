"""Rule 9, `dot_leaders`: cut the dot leaders out of kept table and contents
rows. Your decisions: per book like every rule, on in the
default; `.lines.json` keeps the OCR text; "|" separators go too, only in
the lines the rule changed."""

import sys
from pathlib import Path

import pytest

from ocr_pipeline import cli
from ocr_pipeline.assemble import (
    _DraftLine,
    line_records,
    lines_path,
    mark_cleaned,
    read_lines,
    render,
    write_lines,
)
from ocr_pipeline.book import Rules, default_rules, load_book
from ocr_pipeline.noise_filter import clean_line, clean_lines

RULES = default_rules()


def _off(rules: Rules) -> Rules:
    return rules.model_copy(
        update={"dot_leaders": rules.dot_leaders.model_copy(update={"enabled": False})}
    )


# OCR-like table and contents rows (made up, in the shapes tesseract gives)
@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("Region A. _.._.----------. 55, 277 39, 599", "Region A 55, 277 39, 599"),
        ("Northern___.__--.---.-----. 209, 248", "Northern 209, 248"),
        (
            "Closing Chapter________-__-_-----_------ 59",
            "Closing Chapter 59",
        ),
        # "|" goes in a line the rule changed (decision 3)
        ("Western.____.-.--.-----.-.| 1,574, 877", "Western 1,574, 877"),
        (
            "Eastern__............-.----.| 1,389,474 | 1, 003, 664 | 403, 600",
            "Eastern 1,389,474 1, 003, 664 403, 600",
        ),
    ],
)
def test_leaders_are_cut_out(raw: str, clean: str) -> None:
    assert clean_line(raw, RULES) == clean


@pytest.mark.parametrize(
    "line",
    [
        "Ibid., p. 12.",  # one dot before a number
        "see the list, etc.. 5 more",  # two dots: under the 3 the rule needs
        # a quotation's spaced ellipsis + footnote number
        "to the very end. . . 2",
        "in 1960--1961 the firm",  # no letter right before the run
        "a | b 12",  # "|" stays in a line the rule didn't change
        "--- 12",  # no word before it
        "## Spread 12",  # Markdown-structural
        "* Region A. _.._.----------. 55",  # Markdown-structural
        "Sales grew from 200,000 to 4,000,000 units in 1961.",
    ],
)
def test_other_lines_stay_as_they_are(line: str) -> None:
    assert clean_line(line, RULES) == line


def test_switched_off_it_changes_nothing() -> None:
    assert clean_line("Northern___.__--.---.-----. 209", _off(RULES)) == (
        "Northern___.__--.---.-----. 209"
    )


def test_it_is_in_the_default_and_a_book_file_can_switch_it_off(
    tmp_path: Path,
) -> None:
    assert RULES.dot_leaders.enabled
    path = tmp_path / "book.toml"
    path.write_text("[rules.dot_leaders]\nenabled = false\n")
    assert not load_book(path).rules.dot_leaders.enabled


# --- .lines.json keeps the OCR text (decision 2) ------------------------------

RAW = "Northern___.__--.---.-----. 209, 248"


def _records(*texts: str) -> list:  # type: ignore[type-arg]
    return line_records([_DraftLine(t, ocr=True, score=90.0) for t in texts])


def test_the_record_keeps_the_ocr_text_and_the_note_shows_the_clean_one() -> None:
    records, n = mark_cleaned(_records("Northern", RAW))
    assert n == 1
    assert records[1]["text"] == RAW
    assert records[1]["clean"] == "Northern 209, 248"
    assert "clean" not in records[0]
    assert render(records) == "Northern\nNorthern 209, 248"


def test_only_kept_ocr_lines_are_cleaned() -> None:
    header = line_records([_DraftLine(RAW)])  # not OCR: header, headings
    assert mark_cleaned(header) == (header, 0)
    filtered = [{**r, "status": "filtered"} for r in _records(RAW)]
    assert mark_cleaned(filtered)[1] == 0  # type: ignore[arg-type]


def test_cleaning_again_with_the_rule_off_brings_the_ocr_text_back() -> None:
    records, _ = mark_cleaned(_records(RAW))
    again, n = mark_cleaned(records, _off(RULES))
    assert n == 0
    assert render(again) == RAW


def _filter(note: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["ocr-pipeline", "filter", str(note)])
    cli.main()


def test_filter_cleans_the_note_keeps_lines_json_raw_and_is_stable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    note = tmp_path / "note.md"
    records = _records("Table 3.", RAW)
    note.write_text(render(records))
    write_lines(note, records)
    _filter(note, monkeypatch)
    assert note.read_text() == "Table 3.\nNorthern 209, 248"
    assert [r["text"] for r in read_lines(note)] == ["Table 3.", RAW]
    saved = (note.read_text(), lines_path(note).read_text())
    _filter(note, monkeypatch)  # a second run changes nothing
    assert (note.read_text(), lines_path(note).read_text()) == saved


def test_a_note_without_lines_json_is_cleaned_in_place_but_not_its_frontmatter() -> (
    None
):
    text = f"---\ntitle: {RAW}\n---\n{RAW}"
    assert clean_lines(text) == (f"---\ntitle: {RAW}\n---\nNorthern 209, 248", 1)
