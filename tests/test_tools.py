"""tools.run against real processes, pdf_page_count with a stubbed run, and
page_size on generated PNGs."""

import struct
import subprocess
import sys
import zlib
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


def _png(width: int, height: int) -> bytes:
    """A minimal valid PNG of the given size (one grey pixel row per line)."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\x80" * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def test_page_size_reads_the_png_header(tmp_path: Path) -> None:
    png = tmp_path / "page.png"
    png.write_bytes(_png(300, 7))
    assert tools.page_size(png) == (300, 7)


@pytest.mark.parametrize("content", [b"", b"not a png at all, just text", b"\x89PNG"])
def test_page_size_of_a_file_that_isnt_a_png_is_a_tool_error(
    tmp_path: Path, content: bytes
) -> None:
    bad = tmp_path / "page.png"
    bad.write_bytes(content)
    with pytest.raises(tools.ToolError):
        tools.page_size(bad)


def test_page_size_of_a_missing_file_is_a_tool_error(tmp_path: Path) -> None:
    with pytest.raises(tools.ToolError):
        tools.page_size(tmp_path / "none.png")
