"""Assembly and CLI wiring, with rendering/OCR stubbed out (no tools needed)."""

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import fake_process_page

from ocr_pipeline import cli
from ocr_pipeline.assemble import assemble_note, record_path, removal_record
from ocr_pipeline.config import PipelineConfig
from ocr_pipeline.tools import ToolError


def test_assemble_note_orders_spreads_by_page(
    make_config: Callable[..., PipelineConfig],
) -> None:
    results = {p: fake_process_page(make_config(), p) for p in (2, 1)}
    note, _, _ = assemble_note(make_config(), results)
    assert note.startswith("---\ntitle: Sample Book\n")
    assert note.index("## Spread 1") < note.index("## Spread 2")


def test_assemble_note_without_header(
    make_config: Callable[..., PipelineConfig],
) -> None:
    results = {1: fake_process_page(make_config(), 1)}
    note, _, _ = assemble_note(make_config(no_header=True), results)
    assert note == "\n## Spread 1\n\nLeft 1.\n\nRight 1.\n"


def test_removal_record_attaches_the_spread_of_each_removed_line() -> None:
    text = "intro\n## Spread 4\nkept\nG\n## Spread 5\nXII"
    removed = [(4, "G"), (6, "XII")]
    assert removal_record(text, removed) == [
        {"spread": 4, "line": 4, "text": "G"},
        {"spread": 5, "line": 6, "text": "XII"},
    ]


def test_removal_record_before_any_spread_has_no_spread() -> None:
    assert removal_record("G\n## Spread 1", [(1, "G")]) == [
        {"spread": None, "line": 1, "text": "G"}
    ]


def test_record_path_sits_next_to_the_note() -> None:
    assert record_path(Path("/v/Books/Vol. 2.md")) == Path(
        "/v/Books/Vol. 2.removed.json"
    )


@pytest.mark.usefixtures("stub_ocr")
def test_full_run_writes_note_with_failed_spread_marked(
    make_config: Callable[..., PipelineConfig],
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = make_config()
    cli._run_pipeline(config)
    note = config.out_file.read_text()
    assert [f"## Spread {p}" in note for p in (1, 2, 3)] == [True] * 3
    assert note.endswith("## Spread 3\n\n_[failed]_ Reason: [Error Placeholder]")
    assert "(1 failed to process)" in capsys.readouterr().out
    record = json.loads(record_path(config.out_file).read_text())
    assert record["note"] == "out.md"
    [entry] = record["runs"]
    assert entry["command"] == "run"
    # blank runs are collapsed and recorded too; the first is the header's
    removed = [(r["spread"], r["text"]) for r in entry["removed"]]
    assert removed[0] == (None, "")
    assert [r for r in removed if r[1]] == [
        (1, "BIBLIOGRAPHY 101"),
        (2, "BIBLIOGRAPHY 102"),
    ]
    assert "BIBLIOGRAPHY" not in note


@pytest.mark.usefixtures("stub_ocr")
def test_a_new_run_replaces_the_record(
    make_config: Callable[..., PipelineConfig],
) -> None:
    config = make_config()
    cli._run_pipeline(config)
    cli._run_pipeline(config)
    record = json.loads(record_path(config.out_file).read_text())
    assert len(record["runs"]) == 1


@pytest.mark.usefixtures("stub_ocr")
def test_partial_run_writes_only_requested_pages(
    make_config: Callable[..., PipelineConfig],
) -> None:
    config = make_config(start=2, end=2)
    cli._run_pipeline(config)
    note = config.out_file.read_text()
    assert "## Spread 2" in note
    assert "## Spread 1" not in note and "## Spread 3" not in note


def test_filter_command_dry_run_reports_without_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    note = tmp_path / "note.md"
    note.write_text("Real sentence.\nBIBLIOGRAPHY 139\n")
    monkeypatch.setattr(sys, "argv", ["ocr-pipeline", "filter", str(note), "--dry-run"])
    cli.main()
    assert note.read_text() == "Real sentence.\nBIBLIOGRAPHY 139\n"
    assert not record_path(note).exists()
    assert capsys.readouterr().out == (
        "would remove 1 lines:\n      2  'BIBLIOGRAPHY 139'\n"
    )


def test_filter_command_rewrites_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    note = tmp_path / "note.md"
    note.write_text("Real sentence.\nBIBLIOGRAPHY 139\n")
    monkeypatch.setattr(sys, "argv", ["ocr-pipeline", "filter", str(note)])
    cli.main()
    assert note.read_text() == "Real sentence.\n"


def test_filter_command_records_collapsed_blank_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    note = tmp_path / "note.md"
    note.write_text("## Spread 7\nReal sentence.\n\n\n\nMore text.\n")
    monkeypatch.setattr(sys, "argv", ["ocr-pipeline", "filter", str(note)])
    cli.main()
    assert note.read_text() == "## Spread 7\nReal sentence.\n\nMore text.\n"
    removed = json.loads(record_path(note).read_text())["runs"][0]["removed"]
    assert removed == [
        {"spread": 7, "line": n, "text": "", "by": "collapse_blanks", "rule": None,
         "score": None}
        for n in (4, 5)
    ]  # fmt: skip


def test_filter_command_can_keep_blank_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    note = tmp_path / "note.md"
    note.write_text("Real sentence.\n\n\n\nMore text.\n")
    monkeypatch.setattr(
        sys, "argv", ["ocr-pipeline", "filter", str(note), "--no-remove-blank-lines"]
    )
    cli.main()
    assert note.read_text() == "Real sentence.\n\n\n\nMore text.\n"


def test_filter_command_appends_to_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    note = tmp_path / "note.md"
    note.write_text("## Spread 7\nReal sentence.\nBIBLIOGRAPHY 139\n")
    monkeypatch.setattr(sys, "argv", ["ocr-pipeline", "filter", str(note)])
    cli.main()
    note.write_text(note.read_text() + "XII\n")
    cli.main()
    runs = json.loads(record_path(note).read_text())["runs"]
    assert [r["command"] for r in runs] == ["filter", "filter"]
    details = {"by": "noise_filter", "score": None}
    assert runs[0]["removed"] == [
        {"spread": 7, "line": 3, "text": "BIBLIOGRAPHY 139",
         "rule": "head_with_page_marker", **details}
    ]  # fmt: skip
    assert runs[1]["removed"] == [
        {"spread": 7, "line": 3, "text": "XII", "rule": "short_caps", **details}
    ]


def test_an_unreadable_pdf_stops_the_run_with_a_clean_error(
    monkeypatch: pytest.MonkeyPatch, make_config: Callable[..., PipelineConfig]
) -> None:
    def unreadable(pdf: Path) -> int:
        raise ToolError(f"Could not determine page count for {pdf}")

    monkeypatch.setattr(cli, "check_tools", lambda: None)
    monkeypatch.setattr(cli, "pdf_page_count", unreadable)
    config = make_config(total_pages=1)  # the user's value doesn't skip the check
    with pytest.raises(SystemExit, match="Could not determine page count"):
        cli._run_pipeline(config)
    assert not config.out_file.exists()


def test_a_pdf_pdfinfo_rejects_says_so_not_missing_tool(
    monkeypatch: pytest.MonkeyPatch, make_config: Callable[..., PipelineConfig]
) -> None:
    """The tools are checked at start-up, so a failing pdfinfo means a bad
    file, not a missing tool: no install advice, and pdfinfo's own message
    (already printed by `run`) isn't repeated."""

    def rejected(pdf: Path) -> int:
        raise subprocess.CalledProcessError(1, ["pdfinfo"], stderr="Syntax Error")

    monkeypatch.setattr(cli, "check_tools", lambda: None)
    monkeypatch.setattr(cli, "pdf_page_count", rejected)
    config = make_config()
    with pytest.raises(SystemExit) as e:
        cli._run_pipeline(config)
    message = str(e.value.code)
    assert message.startswith(f"cannot read {config.pdf} as a PDF")
    assert "brew install" not in message and "Syntax Error" not in message
    assert not config.out_file.exists()
