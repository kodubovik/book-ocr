import dataclasses

import pytest
from conftest import make_line

from ocr_pipeline.models import OcrBox, OcrLine, OcrWord, SpreadResult, SpreadStatus


def test_successful_spread_renders_heading_and_both_halves() -> None:
    result = SpreadResult(
        page=3,
        status=SpreadStatus.SUCCESS,
        left=(make_line("Left text."),),
        right=(make_line("Right."),),
    )
    assert result.to_markdown() == "\n## Spread 3\n\nLeft text.\n\nRight.\n"


def test_failed_spread_renders_heading_and_placeholder_marker() -> None:
    result = SpreadResult(
        page=3, status=SpreadStatus.ERROR, error="pdftoppm wrote no file"
    )
    # the reason stays out of the note for now (OCR-16 placeholder)
    assert result.to_markdown() == (
        "\n## Spread 3\n\n_[failed]_ Reason: [Error Placeholder]"
    )


def test_success_is_derived_from_status() -> None:
    assert SpreadResult(page=1, status=SpreadStatus.SUCCESS).success
    assert not SpreadResult(page=1, status=SpreadStatus.ERROR, error="x").success


def test_a_failed_spread_needs_an_error_detail() -> None:
    with pytest.raises(ValueError, match="needs a detail"):
        SpreadResult(page=1, status=SpreadStatus.ERROR)


def test_spread_result_is_immutable() -> None:
    result = SpreadResult(page=1, status=SpreadStatus.SUCCESS)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.page = 2  # type: ignore[misc]


def _word(text: str, confidence: float) -> OcrWord:
    return OcrWord(text, confidence, OcrBox(0, 0, 1, 1))


def test_line_text_joins_its_words_with_one_space() -> None:
    assert OcrLine(1, (_word("two", 90), _word("words", 80))).text == "two words"


def test_line_score_is_the_lowest_word_confidence() -> None:
    assert OcrLine(1, (_word("good", 90), _word("bad", 12))).score == 12


def test_line_score_ignores_punctuation_only_tokens() -> None:
    line = OcrLine(1, (_word("word", 90), _word(".", 0), _word("...", 3)))
    assert line.score == 90


def test_line_of_only_punctuation_has_no_score() -> None:
    assert OcrLine(1, (_word("'", 58),)).score is None


def _rendered(*lines: OcrLine) -> str:
    result = SpreadResult(page=1, status=SpreadStatus.SUCCESS, left=lines)
    return result.to_markdown().removeprefix("\n## Spread 1\n\n")


def test_rendering_separates_paragraphs_with_a_blank_line() -> None:
    lines = (make_line("one"), make_line("two"), make_line("three", paragraph=2))
    assert _rendered(*lines) == "one\ntwo\n\nthree\n\n\n"


def test_rendering_stitches_a_hyphen_within_a_paragraph() -> None:
    assert (
        _rendered(make_line("the bio-"), make_line("logy of")) == "the biology of\n\n\n"
    )


def test_rendering_never_stitches_across_paragraphs() -> None:
    lines = (make_line("the bio-"), make_line("logy", paragraph=2))
    assert _rendered(*lines) == "the bio-\n\nlogy\n\n\n"


def test_rendering_a_side_with_no_lines_gives_one_newline() -> None:
    result = SpreadResult(page=1, status=SpreadStatus.SUCCESS)
    assert result.to_markdown() == "\n## Spread 1\n\n\n\n\n"
