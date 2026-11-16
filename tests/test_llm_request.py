"""Removed lines, decoys, batches and the prompt."""

import json
from pathlib import Path

import pytest

from ocr_pipeline.llm.request import (
    LineToJudge,
    build_batches,
    build_messages,
    decoy_candidates,
    load_removed_lines,
)

PROSE = "The cell membrane keeps its own boundary while every part of it changes."
NOTE = "\n".join(
    [
        "# Book",  # 1: before the first spread
        PROSE,  # 2: no spread yet, never a decoy
        "## Spread 1",  # 3
        PROSE,  # 4: a decoy candidate
        "short line",  # 5: too short
        "137 138 139 140 141 142 143 144 145 146 147 148 149 150 151",  # 6: no words
        "## Spread 2",  # 7
        "### " + PROSE,  # 8: a heading
        PROSE,  # 9: a decoy candidate
        PROSE,  # 10: taken by a removed line in the tests below
    ]
)


def _write_record(tmp_path: Path, runs: list[list[dict[str, object]]]) -> Path:
    note = tmp_path / "note.md"
    note.write_text(NOTE)
    record = {"note": str(note), "runs": [{"removed": r} for r in runs]}
    (tmp_path / "note.removed.json").write_text(json.dumps(record))
    return note


def test_load_skips_blank_lines_and_lines_before_the_first_spread(
    tmp_path: Path,
) -> None:
    note = _write_record(
        tmp_path,
        [
            [
                {"spread": None, "line": 1, "text": "front matter"},
                {"spread": 1, "line": 5, "text": "137"},
                {"spread": 1, "line": 6, "text": ""},
                {"spread": 2, "line": 9, "text": "  "},
            ],
            [{"spread": 2, "line": 12, "text": "INTRODUCTION xiv"}],
        ],
    )
    assert load_removed_lines(note) == [
        LineToJudge(1, 5, "137"),
        LineToJudge(2, 12, "INTRODUCTION xiv"),
    ]


def test_load_rejects_a_line_recorded_twice(tmp_path: Path) -> None:
    entry = {"spread": 1, "line": 5, "text": "137"}
    note = _write_record(tmp_path, [[entry], [entry]])
    with pytest.raises(ValueError, match="appears twice"):
        load_removed_lines(note)


def test_decoys_are_prose_lines_inside_spreads_with_free_ids() -> None:
    decoys = decoy_candidates(NOTE, exclude={(2, 10)})
    assert decoys == [
        LineToJudge(1, 4, PROSE, decoy=True),
        LineToJudge(2, 9, PROSE, decoy=True),
    ]


REMOVED = [LineToJudge(5, n, f"noise {n}") for n in range(1, 6)]


def _batches(seed: int = 0, size: int = 2, decoys: int = 1) -> list[list[LineToJudge]]:
    return build_batches(
        REMOVED, NOTE, batch_size=size, decoys_per_batch=decoys, seed=seed
    )


def test_batches_keep_removed_lines_in_order_with_decoys_mixed_in() -> None:
    batches = _batches()
    assert [len(b) for b in batches] == [3, 3, 2]
    assert [line for b in batches for line in b if not line.decoy] == REMOVED
    assert all(sum(line.decoy for line in b) == 1 for b in batches)


def test_every_id_in_a_run_is_unique() -> None:
    keys = [line.key for b in _batches() for line in b]
    assert len(keys) == len(set(keys))


def test_the_same_seed_gives_the_same_batches() -> None:
    assert _batches(seed=7) == _batches(seed=7)


def test_too_few_prose_lines_for_the_decoys_is_an_error() -> None:
    with pytest.raises(ValueError, match="decoys wanted"):
        _batches(decoys=2)


def test_no_decoys() -> None:
    assert [line for b in _batches(decoys=0) for line in b] == REMOVED


def test_messages_carry_the_ids_and_text_but_not_the_decoy_flag() -> None:
    batch = [LineToJudge(5, 10, "137"), LineToJudge(9, 20, PROSE, decoy=True)]
    system, user = build_messages(batch)
    assert system["role"] == "system"
    assert '"verdicts"' in system["content"]  # the answer schema
    assert json.loads(user["content"]) == {
        "removed_lines": [
            {"spread_number": 5, "line_number": 10, "text": "137"},
            {"spread_number": 9, "line_number": 20, "text": PROSE},
        ]
    }
