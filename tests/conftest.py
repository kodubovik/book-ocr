"""Shared fixtures: sample data and configs that don't need real PDFs or tools."""

import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from ocr_pipeline import cli
from ocr_pipeline.config import PipelineConfig
from ocr_pipeline.models import OcrBox, OcrLine, OcrWord, SpreadResult, SpreadStatus

FIXTURES = Path(__file__).parent / "fixtures"

FakeRun = Callable[[Sequence[str | Path]], subprocess.CompletedProcess[str]]


@pytest.fixture
def tesseract_tsv() -> str:
    """Tesseract TSV output: two paragraphs in block 1 (one with a hyphenated
    line break and words out of x-order, one starting with a straight double
    quote) and one paragraph in block 2."""
    return (FIXTURES / "tesseract_sample.tsv").read_text()


@pytest.fixture
def fake_run() -> Callable[[str, int], FakeRun]:
    """Build a stand-in for tools.run that returns canned stdout."""

    def make(stdout: str, returncode: int = 0) -> FakeRun:
        def run(
            cmd: Sequence[str | Path], check: bool = False
        ) -> subprocess.CompletedProcess[str]:
            if check and returncode != 0:
                raise subprocess.CalledProcessError(returncode, list(cmd), stdout, "")
            return subprocess.CompletedProcess(list(cmd), returncode, stdout, "")

        return run

    return make


@pytest.fixture
def pdf_file(tmp_path: Path) -> Path:
    """A non-empty file that passes PipelineConfig's PDF check. Its content is
    never read, because tests that use it stub out rendering."""
    pdf = tmp_path / "book.pdf"
    pdf.write_bytes(b"%PDF-1.4 stub")
    return pdf


@pytest.fixture
def make_config(tmp_path: Path, pdf_file: Path) -> Callable[..., PipelineConfig]:
    """Build a PipelineConfig in tmp_path; keyword arguments override fields."""

    def make(**overrides: object) -> PipelineConfig:
        data: dict[str, object] = {
            "pdf": pdf_file,
            "out_file": tmp_path / "out.md",
            "temp_work_dir": tmp_path / "work",
            "title": "Sample Book",
        }
        data.update(overrides)
        return PipelineConfig.model_validate(data)

    return make


def make_line(text: str, paragraph: int = 1) -> OcrLine:
    """An OcrLine with one word per space-separated token."""
    box = OcrBox(0, 0, 1, 1)
    return OcrLine(paragraph, tuple(OcrWord(t, 90.0, box) for t in text.split()))


def fake_process_page(config: PipelineConfig, p: int) -> SpreadResult:
    if p == 3:
        return SpreadResult(page=p, status=SpreadStatus.ERROR, error="stub failure")
    # each successful spread carries one running head the filter must remove
    left = (make_line(f"Left {p}."), make_line(f"BIBLIOGRAPHY {100 + p}"))
    return SpreadResult(
        page=p,
        status=SpreadStatus.SUCCESS,
        left=left,
        right=(make_line(f"Right {p}."),),
    )


@pytest.fixture
def stub_ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 3-page book whose page 3 fails to render."""
    monkeypatch.setattr(cli, "check_tools", lambda: None)
    monkeypatch.setattr(cli, "pdf_page_count", lambda pdf: 3)
    monkeypatch.setattr(cli, "process_page", fake_process_page)
