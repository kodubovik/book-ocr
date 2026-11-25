"""The `.lines.json` sidecar: each kept OCR line's score, numbered as the note
numbers it (M3-1, README decision 36)."""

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
    LineScore,
    StaleLineScores,
    _spread_lines,
    assemble_note,
    lines_path,
    read_line_scores,
    renumber_line_scores,
    write_line_scores,
)
from ocr_pipeline.config import PipelineConfig
from ocr_pipeline.models import OcrBox, OcrLine, OcrWord, SpreadResult, SpreadStatus


def _line(text: str, score: float, paragraph: int = 1) -> OcrLine:
    """An OcrLine whose word tokens all have confidence `score`."""
    box = OcrBox(0, 0, 1, 1)
    return OcrLine(paragraph, tuple(OcrWord(t, score, box) for t in text.split()))


def _spread(
    page: int, left: tuple[OcrLine, ...], right: tuple[OcrLine, ...] = ()
) -> SpreadResult:
    return SpreadResult(page=page, status=SpreadStatus.SUCCESS, left=left, right=right)


def test_every_kept_ocr_line_gets_its_note_line_number_and_score(
    make_config: Callable[..., PipelineConfig],
) -> None:
    left = (_line("Real sentence.", 91.0), _line("BIBLIOGRAPHY 139", 95.0))
    right = (_line("Sely, reptides .", 22.3),)
    note, _, scores = assemble_note(make_config(), {5: _spread(5, left, right)})
    lines = note.split("\n")
    assert scores == [
        {
            "spread": 5,
            "line": lines.index("Real sentence.") + 1,
            "score": 91.0,
            "text": "Real sentence.",
        },
        {
            "spread": 5,
            "line": lines.index("Sely, reptides .") + 1,
            "score": 22.3,
            "text": "Sely, reptides .",
        },
    ]


def test_a_hyphen_stitched_line_takes_the_lowest_score(
    make_config: Callable[..., PipelineConfig],
) -> None:
    left = (_line("- YA e “te, -", 17.6), _line("3 t *e \\", 0.0))
    _, _, scores = assemble_note(make_config(no_header=True), {5: _spread(5, left)})
    assert [(s["text"], s["score"]) for s in scores] == [("- YA e “te, 3 t *e \\", 0.0)]


def test_a_punctuation_only_line_is_kept_with_no_score(
    make_config: Callable[..., PipelineConfig],
) -> None:
    left = (_line("Real sentence.", 91.0), _line("— — . . — —", 50.0, paragraph=2))
    _, _, scores = assemble_note(make_config(no_header=True), {5: _spread(5, left)})
    assert scores[-1]["score"] is None


def test_a_failed_spread_has_no_scored_lines(
    make_config: Callable[..., PipelineConfig],
) -> None:
    failed = SpreadResult(page=3, status=SpreadStatus.ERROR, error="stub")
    _, _, scores = assemble_note(make_config(), {3: failed})
    assert scores == []


_texts = st.sampled_from(["Real text.", "bio-", "logy", "-", "a", "x - y", "end-"])
_ocr_lines = st.lists(st.builds(make_line, _texts, st.integers(1, 3)), max_size=6).map(
    lambda lines: tuple(sorted(lines, key=lambda line: line.paragraph))
)


@given(left=_ocr_lines, right=_ocr_lines)
def test_scored_lines_always_match_the_rendered_markdown(
    left: tuple[OcrLine, ...], right: tuple[OcrLine, ...]
) -> None:
    """The sidecar's line numbers are only right if its lines are exactly the
    ones `to_markdown` prints; `_spread_lines` raises if they ever drift."""
    result = _spread(1, left, right)
    assert [d.text for d in _spread_lines(result)] == result.to_markdown().split("\n")


def test_renumbering_drops_removed_lines_and_shifts_the_rest() -> None:
    scores: list[LineScore] = [
        {"spread": 1, "line": 2, "score": 9.0, "text": "a"},
        {"spread": 1, "line": 4, "score": 8.0, "text": "XII"},
        {"spread": 1, "line": 7, "score": 7.0, "text": "c"},
    ]
    assert renumber_line_scores(scores, [(1, ""), (4, "XII"), (5, "")]) == [
        {"spread": 1, "line": 1, "score": 9.0, "text": "a"},
        {"spread": 1, "line": 4, "score": 7.0, "text": "c"},
    ]


def test_reading_checks_the_scores_still_match_the_note(tmp_path: Path) -> None:
    note = tmp_path / "note.md"
    note.write_text("## Spread 1\nReal sentence.\n")
    entry: LineScore = {"spread": 1, "line": 2, "score": 9.0, "text": "Real sentence."}
    write_line_scores(note, [entry])
    assert read_line_scores(note) == [entry]
    note.write_text("## Spread 1\nEdited by hand.\n")
    with pytest.raises(StaleLineScores, match="line 2 should be 'Real sentence.'"):
        read_line_scores(note)


@pytest.mark.usefixtures("stub_ocr")
def test_run_writes_a_sidecar_that_matches_the_note(
    make_config: Callable[..., PipelineConfig],
) -> None:
    config = make_config()
    cli._run_pipeline(config)
    record = json.loads(lines_path(config.out_file).read_text())
    assert record["note"] == "out.md"
    assert [e["text"] for e in record["lines"]] == [
        "Left 1.",
        "Right 1.",
        "Left 2.",
        "Right 2.",
    ]
    assert read_line_scores(config.out_file) == record["lines"]


@pytest.mark.usefixtures("stub_ocr")
def test_filter_keeps_the_sidecar_in_step_with_the_note(
    make_config: Callable[..., PipelineConfig], monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_config()
    cli._run_pipeline(config)
    note = config.out_file
    # a line the filter will remove, above every scored line
    lines = note.read_text().split("\n")
    lines.insert(lines.index("## Spread 1") + 1, "XII")
    note.write_text("\n".join(lines))
    write_line_scores(
        note,
        [
            {**e, "line": int(e["line"]) + 1}
            for e in json.loads(lines_path(note).read_text())["lines"]
        ],
    )
    monkeypatch.setattr(sys, "argv", ["ocr-pipeline", "filter", str(note)])
    cli.main()
    assert "XII" not in note.read_text()
    assert len(read_line_scores(note)) == 4
