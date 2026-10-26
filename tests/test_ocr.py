import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from conftest import FakeRun

from ocr_pipeline import ocr
from ocr_pipeline.config import PipelineConfig
from ocr_pipeline.tools import PDFTOPPM, ToolError


def test_ocr_tsv_rebuilds_paragraphs(
    monkeypatch: pytest.MonkeyPatch,
    fake_run: Callable[..., FakeRun],
    tesseract_tsv: str,
) -> None:
    monkeypatch.setattr(ocr, "run", fake_run(tesseract_tsv))
    text = ocr.ocr_tsv("half.png", "eng", 6)
    assert text == (
        # words sorted by x, hyphenated line break stitched
        "Hello world\nthe biology of\n\n"
        # the straight double quote survives (csv.QUOTE_NONE)
        '"quoted text\n\n'
        # new block -> new paragraph; whitespace-only word dropped
        "Second block\n"
    )


def test_ocr_tsv_raises_when_tesseract_fails(
    monkeypatch: pytest.MonkeyPatch, fake_run: Callable[..., FakeRun]
) -> None:
    monkeypatch.setattr(ocr, "run", fake_run("garbage", returncode=1))
    with pytest.raises(subprocess.CalledProcessError):
        ocr.ocr_tsv("half.png", "eng", 6)


class FakeTools:
    """Stand-ins for the tools process_page drives. pdftoppm writes
    `<prefix>.png` unless the prefix ends with one of `no_file`; tesseract
    returns `tsv`, or fails on images whose name ends with `fail_ocr`."""

    def __init__(
        self, tsv: str, no_file: tuple[str, ...] = (), fail_ocr: str = ""
    ) -> None:
        self.tsv = tsv
        self.no_file = no_file
        self.fail_ocr = fail_ocr

    def run(
        self, cmd: Sequence[str | Path], check: bool = False
    ) -> subprocess.CompletedProcess[str]:
        args = [str(c) for c in cmd]
        if args[0] == PDFTOPPM:
            if not args[-1].endswith(self.no_file or ("\0",)):
                Path(args[-1] + ".png").write_bytes(b"png")
            return subprocess.CompletedProcess(args, 0, "", "")
        if self.fail_ocr and args[1].endswith(self.fail_ocr):
            raise subprocess.CalledProcessError(1, args, "", "tesseract died")
        return subprocess.CompletedProcess(args, 0, self.tsv, "")


@pytest.fixture
def config(make_config: Callable[..., PipelineConfig]) -> PipelineConfig:
    cfg = make_config()
    cfg.temp_work_dir.mkdir()
    return cfg


def _use(monkeypatch: pytest.MonkeyPatch, tools: FakeTools) -> None:
    monkeypatch.setattr(ocr, "run", tools.run)
    monkeypatch.setattr(ocr, "page_size", lambda png: (200, 100))


def _pngs(config: PipelineConfig) -> list[str]:
    return sorted(p.name for p in config.temp_work_dir.iterdir())


def test_process_page_ocrs_both_halves_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch, config: PipelineConfig, tesseract_tsv: str
) -> None:
    _use(monkeypatch, FakeTools(tesseract_tsv))
    result = ocr.process_page(config, 4)
    assert result.success
    assert result.left == result.right != ""
    assert result.error == ""
    assert _pngs(config) == []


def test_process_page_fails_when_a_crop_writes_no_file(
    monkeypatch: pytest.MonkeyPatch, config: PipelineConfig, tesseract_tsv: str
) -> None:
    _use(monkeypatch, FakeTools(tesseract_tsv, no_file=("_R",)))
    result = ocr.process_page(config, 4)
    assert not result.success
    assert "wrote no file" in result.error
    assert "page_004_R.png" in result.error
    # the evidence stays in the work dir
    assert _pngs(config) == ["page_004.png", "page_004_L.png"]


def test_process_page_fails_when_tesseract_fails_on_one_half(
    monkeypatch: pytest.MonkeyPatch, config: PipelineConfig, tesseract_tsv: str
) -> None:
    _use(monkeypatch, FakeTools(tesseract_tsv, fail_ocr="_R.png"))
    result = ocr.process_page(config, 4)
    assert not result.success
    assert result.left == result.right == ""
    assert "tesseract died" in result.error
    assert "page_004_R.png" in result.error
    assert _pngs(config) == ["page_004.png", "page_004_L.png", "page_004_R.png"]


def test_process_page_fails_when_the_page_size_is_unreadable(
    monkeypatch: pytest.MonkeyPatch, config: PipelineConfig, tesseract_tsv: str
) -> None:
    def unreadable(png: Path) -> tuple[int, int]:
        raise ToolError(f"{png} can not get image width and height")

    _use(monkeypatch, FakeTools(tesseract_tsv))
    monkeypatch.setattr(ocr, "page_size", unreadable)
    result = ocr.process_page(config, 4)
    assert not result.success
    assert "page_004.png" in result.error
