import subprocess
from collections.abc import Callable

import pytest
from conftest import FakeRun

from ocr_pipeline import ocr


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
