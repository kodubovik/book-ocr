"""Example tests for the LLM gate, one group per rule in the M2-7 spec."""

import json

import pytest

from ocr_pipeline.llm.models import (
    Accepted,
    NoiseVerdict,
    Rejected,
    RejectionKind,
    RestoreVerdict,
    ReviewVerdict,
)
from ocr_pipeline.llm.validator import validate_response

REQUESTED = [(5, 10), (5, 11)]


def _line(
    spread: object, line: object, verdict: str, **fields: object
) -> dict[str, object]:
    return {"spread_number": spread, "line_number": line, "verdict": verdict, **fields}


def _answer(*verdicts: dict[str, object]) -> str:
    return json.dumps({"verdicts": list(verdicts)})


NOISE_10 = _line(5, 10, "noise")
NOISE_11 = _line(5, 11, "noise")
RESTORE_11 = _line(5, 11, "restore", reason="reads as body text")


def _rejected(raw: str, requested: list[tuple[int, int]] = REQUESTED) -> Rejected:
    result = validate_response(raw, requested)
    assert isinstance(result, Rejected), f"accepted: {result}"
    return result


# A valid answer is accepted -------------------------------------------------


def test_an_answer_for_every_requested_line_is_accepted() -> None:
    result = validate_response(_answer(NOISE_10, RESTORE_11), REQUESTED)
    assert isinstance(result, Accepted)
    assert [type(v) for v in result.verdicts] == [NoiseVerdict, RestoreVerdict]


def test_accepted_verdicts_keep_their_fields() -> None:
    raw = _answer(NOISE_10, _line(5, 11, "review", reason="half a sentence"))
    result = validate_response(raw, REQUESTED)
    assert isinstance(result, Accepted)
    review = result.verdicts[1]
    assert isinstance(review, ReviewVerdict)
    assert (review.spread_number, review.line_number) == (5, 11)
    assert review.reason == "half a sentence"


def test_the_order_of_lines_in_the_answer_does_not_matter() -> None:
    result = validate_response(_answer(NOISE_11, NOISE_10), REQUESTED)
    assert isinstance(result, Accepted)


# Malformed JSON is rejected as unparseable ----------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "Sure! Here are the verdicts:",
        '{"verdicts": [',  # cut off mid-answer
        "{'verdicts': []}",  # Python repr, not JSON
    ],
)
def test_text_that_is_not_json_is_unparseable(raw: str) -> None:
    assert _rejected(raw).kind is RejectionKind.UNPARSEABLE


# A fenced answer is rejected: JSON mode is always on (LLM-14) ---------------


@pytest.mark.parametrize(
    "raw",
    [
        "```json\n" + _answer(NOISE_10, NOISE_11) + "\n```",
        "```\n" + _answer(NOISE_10, NOISE_11) + "\n```",
        "Here you go:\n" + _answer(NOISE_10, NOISE_11),
    ],
    ids=["json fence", "bare fence", "preamble"],
)
def test_json_wrapped_in_anything_is_unparseable(raw: str) -> None:
    assert _rejected(raw).kind is RejectionKind.UNPARSEABLE


def test_whitespace_around_the_json_is_fine() -> None:
    raw = "\n  " + _answer(NOISE_10, NOISE_11) + "\n"
    assert isinstance(validate_response(raw, REQUESTED), Accepted)


# An unknown verdict or a wrong field is a schema error ----------------------


@pytest.mark.parametrize(
    ("label", "raw"),
    [
        ("a list, not an object", "[]"),
        ("null", "null"),
        ("a number", "42"),
        ("no verdicts key", '{"answer": []}'),
        ("an extra top-level key", '{"verdicts": [], "note": "done"}'),
        ("unknown verdict", _answer(NOISE_10, _line(5, 11, "keep"))),
        (
            "no verdict field",
            _answer(NOISE_10, {"spread_number": 5, "line_number": 11}),
        ),
        ("extra field in a verdict", _answer(NOISE_10, _line(5, 11, "noise", x=1))),
        ("noise with a reason", _answer(NOISE_10, _line(5, 11, "noise", reason="x"))),
        ("line number as text", _answer(NOISE_10, _line(5, "11", "noise"))),
        ("line number 0", _answer(NOISE_10, _line(5, 0, "noise"))),
    ],
)
def test_wrong_shape_is_a_schema_error(label: str, raw: str) -> None:
    assert _rejected(raw).kind is RejectionKind.SCHEMA, label


# restore and review need a non-empty reason ---------------------------------


@pytest.mark.parametrize("verdict", ["restore", "review"])
@pytest.mark.parametrize("reason", [None, "", "   "])
def test_restore_and_review_need_a_reason(verdict: str, reason: str | None) -> None:
    extra = {} if reason is None else {"reason": reason}
    raw = _answer(NOISE_10, _line(5, 11, verdict, **extra))
    assert _rejected(raw).kind is RejectionKind.SCHEMA


# The lines must be exactly the requested ones -------------------------------


def test_a_line_that_was_not_requested_is_rejected() -> None:
    raw = _answer(NOISE_10, NOISE_11, _line(9, 99, "noise"))
    assert _rejected(raw).kind is RejectionKind.WRONG_LINES


def test_a_missing_requested_line_is_rejected() -> None:
    assert _rejected(_answer(NOISE_10)).kind is RejectionKind.WRONG_LINES


def test_an_empty_batch_is_rejected() -> None:
    # Silence must not read as "all noise" (V-b).
    assert _rejected(_answer()).kind is RejectionKind.WRONG_LINES


def test_a_line_answered_twice_is_rejected() -> None:
    raw = _answer(NOISE_10, NOISE_10, NOISE_11)
    assert _rejected(raw).kind is RejectionKind.WRONG_LINES


def test_the_same_line_twice_with_different_verdicts_is_rejected() -> None:
    raw = _answer(NOISE_10, NOISE_11, _line(5, 11, "restore", reason="real text"))
    assert _rejected(raw).kind is RejectionKind.WRONG_LINES


def test_swapped_spread_and_line_numbers_are_rejected() -> None:
    raw = _answer(_line(10, 5, "noise"), NOISE_11)
    assert _rejected(raw).kind is RejectionKind.WRONG_LINES


# One failure rejects the whole batch (V-c) ----------------------------------


def test_one_bad_verdict_rejects_the_good_ones_too() -> None:
    raw = _answer(NOISE_10, _line(5, 11, "restore"))  # no reason
    assert _rejected(raw).kind is RejectionKind.SCHEMA


def test_one_unrequested_line_rejects_the_good_ones_too() -> None:
    raw = _answer(NOISE_10, NOISE_11, _line(5, 12, "noise"))
    assert _rejected(raw).kind is RejectionKind.WRONG_LINES


# A rejection carries what retries and debugging need (V-e) ------------------


@pytest.mark.parametrize(
    "raw",
    ["Sure!", "[]", _answer(NOISE_10)],
    ids=["unparseable", "schema", "wrong_lines"],
)
def test_a_rejection_keeps_the_raw_answer_and_says_why(raw: str) -> None:
    rejected = _rejected(raw)
    assert rejected.raw == raw
    assert rejected.message.strip()


def test_a_missing_line_message_names_the_line() -> None:
    assert "(5, 11)" in _rejected(_answer(NOISE_10)).message


# It never raises on bad input -----------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        "\x00",
        "```",
        "```json\n```",
        '{"verdicts": null}',
        '{"verdicts": [null]}',
        '{"verdicts": [[]]}',
        '{"verdicts": {"0": {}}}',
        json.dumps({"verdicts": [_line(5, 10**30, "noise")]}),
        "🙂" * 1000,
    ],
)
def test_odd_input_gives_a_rejection_not_an_exception(raw: str) -> None:
    assert isinstance(validate_response(raw, REQUESTED), Rejected)
