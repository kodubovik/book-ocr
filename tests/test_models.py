import dataclasses

import pytest

from ocr_pipeline.models import SpreadResult


def test_successful_spread_renders_heading_and_both_halves() -> None:
    result = SpreadResult(page=3, success=True, left="Left text.", right="Right.")
    assert result.to_markdown() == "\n## Spread 3\n\nLeft text.\nRight."


def test_failed_spread_renders_heading_and_marker_once() -> None:
    result = SpreadResult(page=3, success=False)
    assert result.to_markdown() == "\n## Spread 3\n\n_[render failed]_"


def test_spread_result_is_immutable() -> None:
    result = SpreadResult(page=1, success=True)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.page = 2  # type: ignore[misc]
