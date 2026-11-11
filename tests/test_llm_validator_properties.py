import pytest
from hypothesis import given
from hypothesis import strategies as st
from llm_strategies import (
    LineId,
    any_raw,
    requested_ids,
    truncated_answers,
    valid_answers,
    wrong_line_answers,
    wrong_shape_answers,
)

from ocr_pipeline.llm.models import Accepted, Rejected, RejectionKind
from ocr_pipeline.llm.validator import validate_response


@given(valid_answers())
def test_valid_answers_accepted(pair: tuple[str, list[LineId]]) -> None:
    """Valid answers are Accepted and contain the expected line numbers."""
    raw, requested = pair
    result = validate_response(raw, requested)
    assert isinstance(result, Accepted)

    answered_pairs_list = [
        (item.spread_number, item.line_number) for item in result.verdicts
    ]
    assert sorted(answered_pairs_list) == sorted(requested)


@given(any_raw, requested_ids)
def test_validation_does_not_raise(raw: str, requested: list[LineId]) -> None:
    """Validation never raises an exception."""
    result = validate_response(raw, requested)
    assert isinstance(result, (Accepted, Rejected))


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [
        (truncated_answers(), RejectionKind.UNPARSEABLE),
        (wrong_line_answers(), RejectionKind.WRONG_LINES),
        (wrong_shape_answers(), RejectionKind.SCHEMA),
    ],
    ids=["truncated", "wrong_lines", "wrong_shape"],
)
@given(data=st.data())
def test_broken_family_gets_its_kind(
    strategy: st.SearchStrategy[tuple[str, list[LineId]]],
    expected: RejectionKind,
    data: st.DataObject,
) -> None:
    raw, requested = data.draw(strategy)
    result = validate_response(raw, requested)
    assert isinstance(result, Rejected)
    assert result.kind == expected
    assert result.raw == raw
