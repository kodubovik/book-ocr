import json

import pytest
from pydantic import ValidationError

from ocr_pipeline.llm.models import (
    NoiseVerdict,
    Rejected,
    RejectionKind,
    RemovedAnswer,
    RestoreVerdict,
    ReviewVerdict,
)


def _answer(*verdicts: dict[str, object]) -> str:
    return json.dumps({"verdicts": list(verdicts)})


def _verdict(verdict: str, **fields: object) -> dict[str, object]:
    return {"spread_number": 5, "line_number": 10, "verdict": verdict, **fields}


def test_each_verdict_parses_into_its_own_class() -> None:
    raw = _answer(
        _verdict("noise"),
        _verdict("restore", reason="real text"),
        _verdict("review", reason="unsure"),
    )
    verdicts = RemovedAnswer.model_validate_json(raw).verdicts
    assert [type(v) for v in verdicts] == [NoiseVerdict, RestoreVerdict, ReviewVerdict]


def test_an_unknown_verdict_is_rejected_by_the_union() -> None:
    with pytest.raises(ValidationError) as caught:
        RemovedAnswer.model_validate_json(_answer(_verdict("keep")))
    assert caught.value.errors()[0]["type"] == "union_tag_invalid"


def test_an_answer_with_extra_keys_is_rejected() -> None:
    with pytest.raises(ValidationError):
        RemovedAnswer.model_validate_json('{"verdicts": [], "note": "done"}')


def test_a_rejection_keeps_the_raw_answer() -> None:
    rejected = Rejected(RejectionKind.UNPARSEABLE, "not JSON", "Sure! Here you go")
    assert rejected.raw == "Sure! Here you go"
