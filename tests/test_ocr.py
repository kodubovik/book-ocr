import csv
import io
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from conftest import FakeRun

from ocr_pipeline import ocr
from ocr_pipeline.config import PipelineConfig
from ocr_pipeline.models import OcrBox, OcrWord, SpreadResult, SpreadStatus
from ocr_pipeline.tools import PDFTOPPM, ToolError


def test_ocr_tsv_returns_lines_from_tesseract_output(
    monkeypatch: pytest.MonkeyPatch,
    fake_run: Callable[..., FakeRun],
    tesseract_tsv: str,
) -> None:
    monkeypatch.setattr(ocr, "run", fake_run(tesseract_tsv))
    lines = ocr.ocr_tsv("half.png", "eng", 6)
    assert [line.text for line in lines] == [
        "Hello world",  # words sorted by x
        "the bio-",  # hyphens stay until rendering
        "logy of",
        '"quoted text',  # the straight double quote survives (csv.QUOTE_NONE)
        "Second block",  # whitespace-only word dropped
    ]


def test_a_spread_renders_the_same_text_as_before_the_line_model(
    monkeypatch: pytest.MonkeyPatch,
    fake_run: Callable[..., FakeRun],
    tesseract_tsv: str,
) -> None:
    monkeypatch.setattr(ocr, "run", fake_run(tesseract_tsv))
    lines = ocr.ocr_tsv("half.png", "eng", 6)
    result = SpreadResult(page=1, status=SpreadStatus.SUCCESS, left=lines)
    assert result.to_markdown().startswith(
        '\n## Spread 1\n\nHello world\nthe biology of\n\n"quoted text\n\nSecond block\n'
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
    """A spread book: 2 book pages per scan, cut into halves."""
    cfg = make_config(pages_per_scan=2)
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
    assert result.left == result.right != ()
    assert result.error == ""
    assert _pngs(config) == []


def test_one_page_per_scan_ocrs_the_whole_page_as_left(
    monkeypatch: pytest.MonkeyPatch,
    make_config: Callable[..., PipelineConfig],
    tesseract_tsv: str,
) -> None:
    config = make_config()  # pages_per_scan defaults to 1
    config.temp_work_dir.mkdir()
    tools = FakeTools(tesseract_tsv)
    _use(monkeypatch, tools)
    result = ocr.process_page(config, 4)
    assert result.success
    assert result.left != () and result.right == ()
    assert _pngs(config) == []
    assert "## Spread 4" in result.to_markdown()


@pytest.mark.parametrize(
    ("sizes", "pages_per_scan", "expected"),
    [
        ([(600.0, 800.0)] * 3, 1, None),
        ([(800.0, 600.0)] * 3, 2, None),
        ([(800.0, 600.0)] * 3, 1, "3 of 3 PDF pages are landscape"),
        ([(600.0, 800.0), (800.0, 600.0)], 2, "1 of 2 PDF pages are portrait"),
        ([(600.0, 600.0)], 2, "1 of 1 PDF pages are portrait"),
    ],
)
def test_shape_warning_when_pages_disagree_with_the_setting(
    sizes: list[tuple[float, float]], pages_per_scan: int, expected: str | None
) -> None:
    warning = ocr.shape_warning(sizes, pages_per_scan)
    if expected is None:
        assert warning is None
    else:
        assert warning is not None and warning.startswith(expected)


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
    assert result.left == result.right == ()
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


def _tsv_rows(tsv: str) -> list[dict[str, str]]:
    return list(
        csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE)
    )


def _word_row(**overrides: str) -> dict[str, str]:
    row = {
        "block_num": "1",
        "par_num": "1",
        "line_num": "1",
        "left": "10",
        "top": "20",
        "width": "30",
        "height": "40",
        "conf": "95.5",
        "text": "word",
    }
    return row | overrides


def test_tsv_to_ocr_lines_keeps_printed_lines_in_reading_order(
    tesseract_tsv: str,
) -> None:
    lines = ocr._tsv_to_ocr_lines(_tsv_rows(tesseract_tsv))
    assert [(line.paragraph, line.text) for line in lines] == [
        (1, "Hello world"),
        (1, "the bio-"),
        (1, "logy of"),
        (2, '"quoted text'),
        (3, "Second block"),
    ]


def test_tsv_to_ocr_lines_keeps_each_words_box_and_confidence() -> None:
    (line,) = ocr._tsv_to_ocr_lines([_word_row()])
    assert line.words == (OcrWord("word", 95.5, OcrBox(10, 20, 30, 40)),)


def test_tsv_to_ocr_lines_orders_words_by_number_not_by_string() -> None:
    rows = [_word_row(left="1053", text="right"), _word_row(left="372", text="left")]
    (line,) = ocr._tsv_to_ocr_lines(rows)
    assert line.text == "left right"


def test_tsv_to_ocr_lines_renumbers_paragraphs_across_blocks() -> None:
    rows = [
        _word_row(block_num="1"),
        _word_row(block_num="2"),
        _word_row(block_num="5"),
    ]
    assert [line.paragraph for line in ocr._tsv_to_ocr_lines(rows)] == [1, 2, 3]


def test_tsv_to_ocr_lines_ignores_rows_without_text() -> None:
    rows = [_word_row(text="", left="bad"), _word_row(text="   ", conf="-1")]
    assert ocr._tsv_to_ocr_lines(rows) == ()


@pytest.mark.parametrize(
    "bad",
    [{"left": "abc"}, {"conf": "abc"}, {"block_num": "abc"}, {"top": None}],
    ids=["left", "conf", "block_num", "truncated row"],
)
def test_a_malformed_row_raises_tool_error_naming_only_that_row(
    bad: dict[str, str],
) -> None:
    rows = [_word_row(text="good"), _word_row(text="broken", **bad)]
    with pytest.raises(ToolError) as caught:
        ocr._tsv_to_ocr_lines(rows)
    assert "broken" in str(caught.value)
    assert "good" not in str(caught.value)
