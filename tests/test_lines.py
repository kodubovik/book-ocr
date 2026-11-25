"""`.lines.json`: every line of the unfiltered note, with a permanent number, a
score and a status. Filtering marks lines, it doesn't drop them (M3-1, K-j)."""

import json
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import make_line
from hypothesis import given
from hypothesis import strategies as st

from ocr_pipeline import cli
from ocr_pipeline.assemble import (
    LineRecord,
    StaleLines,
    _DraftLine,
    _spread_lines,
    assemble_note,
    line_records,
    lines_path,
    mark_filtered,
    read_lines,
    record_path,
    render,
    write_lines,
)
from ocr_pipeline.config import PipelineConfig
from ocr_pipeline.models import OcrBox, OcrLine, OcrWord, SpreadResult, SpreadStatus
from ocr_pipeline.noise_filter import filter_note


def _line(text: str, score: float, paragraph: int = 1) -> OcrLine:
    """An OcrLine whose word tokens all have confidence `score`."""
    box = OcrBox(0, 0, 1, 1)
    return OcrLine(paragraph, tuple(OcrWord(t, score, box) for t in text.split()))


def _spread(
    page: int, left: tuple[OcrLine, ...], right: tuple[OcrLine, ...] = ()
) -> SpreadResult:
    return SpreadResult(page=page, status=SpreadStatus.SUCCESS, left=left, right=right)


def _records(text: str) -> list[LineRecord]:
    return line_records([_DraftLine(t) for t in text.split("\n")])


def test_every_line_is_kept_in_the_record_and_filtered_ones_say_why(
    make_config: Callable[..., PipelineConfig],
) -> None:
    left = (_line("Real sentence.", 91.0), _line("BIBLIOGRAPHY 139", 95.0))
    note, removed, records = assemble_note(
        make_config(no_header=True), {5: _spread(5, left)}
    )
    assert "BIBLIOGRAPHY" not in note
    by_text = {r["text"]: r for r in records if r["text"]}
    assert by_text["Real sentence."] == {
        "line": 4, "spread": 5, "text": "Real sentence.", "ocr": True,
        "score": 91.0, "status": "kept", "by": None, "rule": None,
    }  # fmt: skip
    assert by_text["BIBLIOGRAPHY 139"] == {
        "line": 5, "spread": 5, "text": "BIBLIOGRAPHY 139", "ocr": True,
        "score": 95.0, "status": "filtered", "by": "noise_filter",
        "rule": "head_with_page_marker",
    }  # fmt: skip
    assert not by_text["## Spread 5"]["ocr"]
    assert [r for r in removed if r["text"]] == [
        {"spread": 5, "line": 5, "text": "BIBLIOGRAPHY 139", "by": "noise_filter",
         "rule": "head_with_page_marker", "score": 95.0}
    ]  # fmt: skip


def test_a_hyphen_stitched_line_takes_the_lowest_score(
    make_config: Callable[..., PipelineConfig],
) -> None:
    left = (_line("- YA e “te, -", 17.6), _line("3 t *e \\", 0.0))
    _, _, records = assemble_note(make_config(no_header=True), {5: _spread(5, left)})
    [line] = [r for r in records if r["ocr"]]
    assert (line["text"], line["score"]) == ("- YA e “te, 3 t *e \\", 0.0)


def test_a_punctuation_only_line_has_no_score(
    make_config: Callable[..., PipelineConfig],
) -> None:
    left = (_line("— — . . — —", 50.0),)
    _, _, records = assemble_note(make_config(no_header=True), {5: _spread(5, left)})
    assert [r["score"] for r in records if r["ocr"]] == [None]


def test_a_failed_spread_has_no_ocr_lines(
    make_config: Callable[..., PipelineConfig],
) -> None:
    failed = SpreadResult(page=3, status=SpreadStatus.ERROR, error="stub")
    note, _, records = assemble_note(make_config(), {3: failed})
    assert not any(r["ocr"] for r in records)
    assert render(records) == note


_texts = st.sampled_from(
    ["Real text.", "bio-", "logy", "-", "a", "x - y", "end-", "XII", "t", "— —"]
)
_ocr_lines = st.lists(st.builds(make_line, _texts, st.integers(1, 3)), max_size=6).map(
    lambda lines: tuple(sorted(lines, key=lambda line: line.paragraph))
)


@given(left=_ocr_lines, right=_ocr_lines)
def test_scored_lines_always_match_the_rendered_markdown(
    left: tuple[OcrLine, ...], right: tuple[OcrLine, ...]
) -> None:
    result = _spread(1, left, right)
    assert [d.text for d in _spread_lines(result)] == result.to_markdown().split("\n")


_note_lines = st.lists(
    st.sampled_from(["", "", "Real one.", "XII", "t", "## Spread 4", "BIBLIOGRAPHY 1"]),
    min_size=1,
    max_size=12,
)  # fmt: skip


@given(lines=_note_lines, blanks=st.booleans())
def test_marking_keeps_every_line_and_renders_the_filtered_note(
    lines: list[str], blanks: bool
) -> None:
    """Filtering loses nothing, numbers never change, and the kept lines are
    exactly the note the filter gives. Filtering again holds too."""
    text = "\n".join(lines)
    records = _records(text)
    for _ in range(2):
        before = [(r["line"], r["text"]) for r in records]
        clean, removed = filter_note(render(records), remove_blank_lines=blanks)
        records, entries = mark_filtered(records, removed)
        assert [(r["line"], r["text"]) for r in records] == before
        assert render(records) == clean
        assert [e["text"] for e in entries] == [t for _, t in removed]
        assert all(
            (r["status"] == "filtered") == (r["by"] is not None) for r in records
        )
        assert all(r["rule"] for r in records if r["by"] == "noise_filter")


def test_a_second_filter_uses_the_permanent_numbers() -> None:
    records, _ = mark_filtered(_records("XII\nFirst.\nG\nSecond."), [(1, "XII")])
    # the note is now First./G/Second.: its line 2 is permanent line 3
    records, entries = mark_filtered(records, [(2, "G")])
    assert [(e["line"], e["text"]) for e in entries] == [(3, "G")]
    assert render(records) == "First.\nSecond."


@pytest.mark.parametrize(
    "edited", ["First.\nMine.\nSecond.", "First.", "First.\nSecond.\n"]
)
def test_reading_rejects_an_edited_note(tmp_path: Path, edited: str) -> None:
    note = tmp_path / "note.md"
    note.write_text("First.\nSecond.")
    records = _records("First.\nSecond.")
    write_lines(note, records)
    assert read_lines(note) == records
    note.write_text(edited)
    with pytest.raises(StaleLines, match="overwrites the edits"):
        read_lines(note)


@pytest.mark.usefixtures("stub_ocr")
def test_run_writes_lines_that_match_the_note_and_the_removal_record(
    make_config: Callable[..., PipelineConfig],
) -> None:
    config = make_config()
    cli._run_pipeline(config)
    records = read_lines(config.out_file)
    assert [r["text"] for r in records if r["ocr"] and r["status"] == "kept"] == [
        "Left 1.", "Right 1.", "Left 2.", "Right 2.",
    ]  # fmt: skip
    [run] = json.loads(record_path(config.out_file).read_text())["runs"]
    assert [e["line"] for e in run["removed"]] == [
        r["line"] for r in records if r["status"] == "filtered"
    ]


def _filter(note: Path, monkeypatch: pytest.MonkeyPatch, *options: str) -> None:
    monkeypatch.setattr(sys, "argv", ["ocr-pipeline", "filter", str(note), *options])
    cli.main()


def test_filter_marks_lines_by_their_permanent_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    note = tmp_path / "note.md"
    records, _ = mark_filtered(_records("XII\nFirst.\nMY HEAD 7\nLast."), [(1, "XII")])
    note.write_text(render(records))
    write_lines(note, records)
    _filter(note, monkeypatch, "--extra-heads", "MY HEAD")
    assert note.read_text() == "First.\nLast."
    assert [(r["line"], r["status"]) for r in read_lines(note)] == [
        (1, "filtered"), (2, "kept"), (3, "filtered"), (4, "kept"),
    ]  # fmt: skip
    [run] = json.loads(record_path(note).read_text())["runs"]
    assert [(e["line"], e["rule"]) for e in run["removed"]] == [
        (3, "head_with_page_marker")
    ]


def test_filter_leaves_a_stale_file_alone_and_warns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A hand-typed line the filter removes must not cost another line's
    score (LS-1)."""
    note = tmp_path / "note.md"
    note.write_text("First.\nSecond.")
    write_lines(note, _records("First.\nSecond."))
    saved = lines_path(note).read_text()
    note.write_text("XII\nFirst.\nSecond.\nMine.")
    _filter(note, monkeypatch)
    assert note.read_text() == "First.\nSecond.\nMine."
    assert lines_path(note).read_text() == saved
    assert "warning: note.lines.json doesn't match" in capsys.readouterr().err
    [run] = json.loads(record_path(note).read_text())["runs"]
    assert [(e["line"], e["rule"], e["score"]) for e in run["removed"]] == [
        (1, "short_caps", None)
    ]
