"""The evaluation harness on small hand-made notes, gold and labels."""

import json
import sys
from pathlib import Path

import pytest

from ocr_pipeline import cli
from ocr_pipeline.evaluate import (
    evaluate,
    format_report,
    load_audit_removals,
    load_removals,
    score_spread,
    split_spreads,
)
from ocr_pipeline.metrics import Errors

NOTE = """---
title: Sample
---

# Sample

## Spread 1

Left beok.
JUNK LINE
Right.

## Spread 2

Clean text.
"""


@pytest.fixture
def note(tmp_path: Path) -> Path:
    path = tmp_path / "out.md"
    path.write_text(NOTE)
    record = {
        "note": "out.md",
        "runs": [
            {
                "command": "run",
                "date": "2026-10-26T10:00:00",
                "removed": [
                    {"spread": None, "line": 2, "text": "header junk"},
                    {"spread": 1, "line": 9, "text": "'"},
                    {"spread": 1, "line": 11, "text": "Real text"},
                ],
            },
            {
                "command": "filter",
                "date": "2026-10-26T11:00:00",
                "removed": [{"spread": 2, "line": 15, "text": "|"}],
            },
        ],
    }
    (tmp_path / "out.removed.json").write_text(json.dumps(record))
    return path


@pytest.fixture
def gold(tmp_path: Path) -> Path:
    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()
    (gold_dir / "spread_001.md").write_text("Left book.\nReal text\nRight.\n")
    labels = {
        "spread": 1,
        "missed_noise": ["JUNK LINE"],
        "wrongly_removed": ["Real text"],
    }
    (gold_dir / "spread_001.labels.json").write_text(json.dumps(labels))
    (gold_dir / "spread_002.md").write_text("Clean text.\n")
    (gold_dir / "spread_001.layout.md").write_text("<table>ignored</table>")
    return gold_dir


def test_split_spreads_drops_the_header_and_headings() -> None:
    spreads = split_spreads(NOTE)
    assert list(spreads) == [1, 2]
    assert spreads[2].strip() == "Clean text."


def test_load_removals_collects_every_run_by_spread(note: Path) -> None:
    assert load_removals(note) == {1: ["'", "Real text"], 2: ["|"]}


def test_load_removals_skips_collapsed_blank_lines(tmp_path: Path) -> None:
    note_path = tmp_path / "out.md"
    removed = [
        {"spread": 1, "line": 3, "text": ""},
        {"spread": 1, "line": 4, "text": "JUNK"},
    ]
    record = {"note": "out.md", "runs": [{"removed": removed}]}
    (tmp_path / "out.removed.json").write_text(json.dumps(record))
    assert load_removals(note_path) == {1: ["JUNK"]}


def test_load_removals_without_a_record_is_empty(tmp_path: Path) -> None:
    assert load_removals(tmp_path / "none.md") == {}


def test_precision_and_recall_come_from_the_labels() -> None:
    s = score_spread(
        1,
        "a\nJUNK",
        "a",
        {"missed_noise": ["JUNK"], "wrongly_removed": ["Real"]},
        ["'", "|", "Real"],
    )
    # 3 removed, 1 of them wrongly -> 2 caught; 1 more noise line was missed
    assert (s.removed, s.wrongly_removed, s.missed_noise) == (3, 1, 1)
    assert s.precision == pytest.approx(2 / 3)
    assert s.recall == pytest.approx(2 / 3)
    assert s.warnings == ()


def test_a_missed_noise_line_removed_later_counts_as_caught() -> None:
    """`audit` (M3-2) removes labelled missed noise: it's in the removal
    record now, so it's caught, not missed, and not a warning."""
    s = score_spread(1, "a", "a", {"missed_noise": ["JUNK", "MORE"]}, ["'", "JUNK"])
    # MORE is in neither the note nor the record: still warned about
    assert (s.removed, s.missed_noise) == (2, 0)
    assert s.recall == 1.0
    assert len(s.warnings) == 1 and "'MORE'" in s.warnings[0]


def test_an_audit_removal_not_labelled_noise_counts_as_wrong() -> None:
    """The labels list the noise the rules missed, so a line an `audit` run
    removed that isn't among them is a real line the model took out."""
    s = score_spread(
        1,
        "a",
        "a\nReal line",
        {"missed_noise": ["JUNK"], "wrongly_removed": ["Gone"]},
        ["'", "Gone", "JUNK", "Real line"],
        audit_removed=["JUNK", "Real line"],
    )
    # wrong: Gone (labelled) + Real line (audit, unlabelled); JUNK is caught
    assert (s.removed, s.wrongly_removed, s.missed_noise) == (4, 2, 0)
    assert s.precision == pytest.approx(2 / 4)
    assert s.warnings == (
        "audit removed a line not labelled missed_noise: 'Real line'",
    )


def test_an_audit_removal_labelled_wrongly_removed_counts_once() -> None:
    s = score_spread(
        1, "a", "a", {"wrongly_removed": ["Real"]}, ["Real"], audit_removed=["Real"]
    )
    assert (s.removed, s.wrongly_removed) == (1, 1)
    assert s.warnings == ()


def test_rule_removals_not_labelled_still_count_as_correct() -> None:
    s = score_spread(1, "a", "a", {}, ["'", "|"], audit_removed=[])
    assert (s.removed, s.wrongly_removed) == (2, 0)


def test_load_audit_removals_keeps_only_audit_runs(tmp_path: Path) -> None:
    note_path = tmp_path / "out.audited.md"
    record = {
        "runs": [
            {"command": "run", "removed": [{"spread": 1, "text": "RULE"}]},
            {
                "command": "audit",
                "removed": [
                    {"spread": 1, "text": "MODEL"},
                    {"spread": None, "text": "header"},
                ],
            },
        ]
    }
    (tmp_path / "out.audited.removed.json").write_text(json.dumps(record))
    assert load_audit_removals(note_path) == {1: ["MODEL"]}
    assert load_removals(note_path) == {1: ["RULE", "MODEL"]}


def test_evaluate_counts_an_unlabelled_audit_removal_as_wrong(
    note: Path, gold: Path
) -> None:
    path = note.parent / "out.removed.json"
    record = json.loads(path.read_text())
    record["runs"].append(
        {
            "command": "audit",
            "date": "2026-10-27T10:00:00",
            "removed": [{"spread": 2, "line": 16, "text": "Clean text."}],
        }
    )
    path.write_text(json.dumps(record))
    _, two = evaluate(note, gold)
    assert (two.removed, two.wrongly_removed) == (2, 1)
    assert two.precision == 0.5


def test_no_removals_and_no_noise_gives_no_ratios() -> None:
    s = score_spread(1, "a", "a", {}, [])
    assert (s.precision, s.recall) == (None, None)


def test_labels_that_match_nothing_are_warned_about() -> None:
    s = score_spread(
        1, "a", "a", {"missed_noise": ["typo"], "wrongly_removed": ["gone"]}, []
    )
    assert len(s.warnings) == 2
    assert "'typo'" in s.warnings[0]
    assert "'gone'" in s.warnings[1]


def test_block_anchors_may_point_into_the_gold_or_the_output() -> None:
    blocks = [
        {"role": "figure", "starts": "JUNK", "ends": "JUNK"},
        {"role": "poem", "starts": "Real   text", "lang": "es"},
        {"role": "body", "starts": "typo", "ends": "Right."},
    ]
    s = score_spread(1, "JUNK\nRight.", "Real\ntext Right.", {"blocks": blocks}, [])
    assert s.warnings == ("block 'body' starts not in the gold or the note: 'typo'",)


def test_evaluate_scores_every_gold_spread(note: Path, gold: Path) -> None:
    one, two = evaluate(note, gold)
    assert (one.spread, two.spread) == (1, 2)
    # gold "Left book. Real text Right." vs output "Left beok. JUNK LINE Right.":
    # beok. -> book., JUNK -> Real, LINE -> text
    assert one.words == Errors(3, 5)
    assert (one.removed, one.wrongly_removed, one.missed_noise) == (2, 1, 1)
    assert one.warnings == ()
    assert two.chars == Errors(0, 11)
    assert two.precision == 1.0


def test_report_has_a_row_per_spread_and_a_pooled_total(note: Path, gold: Path) -> None:
    lines = format_report(evaluate(note, gold)).splitlines()
    assert lines[0].split() == [
        "spread", "CER", "WER", "removed", "wrong", "missed", "prec", "recall"
    ]  # fmt: skip
    assert [line.split()[0] for line in lines[1:]] == ["1", "2", "total"]
    assert lines[3].split()[3:6] == ["3", "1", "1"]


@pytest.mark.parametrize(
    ("files", "message"),
    [
        ({"spread_003.md": "x"}, "spread 3 is not in the note"),
        ({"spread_002.md": "   "}, "gold text is empty"),
        (
            {"spread_002.md": "x", "spread_002.labels.json": '{"mixed_noise": []}'},
            "unknown keys",
        ),
        (
            {"spread_002.md": "x", "spread_002.labels.json": '{"spread": 7}'},
            "says spread 7",
        ),
        (
            {
                "spread_002.md": "x",
                "spread_002.labels.json": '{"blocks": [{"role": "x", "start": "x"}]}',
            },
            "block 0: unknown keys",
        ),
        (
            {
                "spread_002.md": "x",
                "spread_002.labels.json": '{"blocks": [{"role": "poem"}]}',
            },
            "needs a role and starts",
        ),
        ({"notes.txt": "x"}, "no spread_NNN.md gold files"),
    ],
)
def test_problems_in_the_gold_are_errors(
    note: Path, tmp_path: Path, files: dict[str, str], message: str
) -> None:
    gold_dir = tmp_path / "bad_gold"
    gold_dir.mkdir()
    for name, text in files.items():
        (gold_dir / name).write_text(text)
    with pytest.raises(ValueError, match=message):
        evaluate(note, gold_dir)


def test_eval_subcommand_prints_the_report(
    note: Path,
    gold: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["ocr-pipeline", "eval", str(note), str(gold)])
    cli.main()
    out = capsys.readouterr().out
    assert out.splitlines()[0].split()[0] == "spread"
    assert "total" in out


def test_eval_subcommand_exits_cleanly_on_a_gold_error(
    note: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = tmp_path / "empty_gold"
    empty.mkdir()
    monkeypatch.setattr(sys, "argv", ["ocr-pipeline", "eval", str(note), str(empty)])
    with pytest.raises(SystemExit, match="gold error: no spread_NNN.md"):
        cli.main()
