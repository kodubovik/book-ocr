"""tools.run against real processes, and pdf_page_count with a stubbed run."""

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import FakeRun

from ocr_pipeline import tools

FAIL = [sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(3)"]


def test_run_returns_stdout_of_a_real_command() -> None:
    r = tools.run([sys.executable, "-c", "print('hi')"])
    assert (r.returncode, r.stdout) == (0, "hi\n")


def test_run_reports_an_unchecked_failure_once_and_returns_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # a Path argument must not break the report (OCR-14)
    r = tools.run([*FAIL, Path("/no/such/file")])
    assert r.returncode == 3
    err = capsys.readouterr().err
    assert err.count("CMD FAILED") == 1
    assert "/no/such/file" in err
    assert "boom" in err


def test_run_with_check_raises_with_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(subprocess.CalledProcessError) as info:
        tools.run(FAIL, check=True)
    assert (info.value.returncode, info.value.stderr) == (3, "boom")
    assert capsys.readouterr().err.count("CMD FAILED") == 1


def test_pdf_page_count_reads_pdfinfo(
    monkeypatch: pytest.MonkeyPatch, fake_run: Callable[..., FakeRun]
) -> None:
    monkeypatch.setattr(tools, "run", fake_run("Title: x\nPages:          85\n"))
    assert tools.pdf_page_count(Path("book.pdf")) == 85


def test_pdf_page_count_raises_without_a_pages_line(
    monkeypatch: pytest.MonkeyPatch, fake_run: Callable[..., FakeRun]
) -> None:
    monkeypatch.setattr(tools, "run", fake_run("Title: x\n"))
    with pytest.raises(tools.ToolError, match="book.pdf"):
        tools.pdf_page_count(Path("book.pdf"))


# real `pdfinfo -f 1 -l 2` output of a spread scan stored portrait, rotated 90°
_PDFINFO_PAGES = """Pages:           85
Page    1 size:  612 x 841 pts
Page    1 rot:   90
Page    2 size:  612 x 841 pts
Page    2 rot:   0
"""


def test_pdf_page_sizes_reads_pdfinfo_and_applies_rotation(
    monkeypatch: pytest.MonkeyPatch, fake_run: Callable[..., FakeRun]
) -> None:
    monkeypatch.setattr(tools, "run", fake_run(_PDFINFO_PAGES))
    sizes = tools.pdf_page_sizes(Path("book.pdf"), 1, 2)
    assert sizes == [(841.0, 612.0), (612.0, 841.0)]
