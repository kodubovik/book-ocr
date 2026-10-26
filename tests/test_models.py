import dataclasses

import pytest

from ocr_pipeline.models import SpreadResult, SpreadStatus


def test_successful_spread_renders_heading_and_both_halves() -> None:
    result = SpreadResult(
        page=3, status=SpreadStatus.SUCCESS, left="Left text.", right="Right."
    )
    assert result.to_markdown() == "\n## Spread 3\n\nLeft text.\nRight."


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
