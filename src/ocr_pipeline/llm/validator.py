"""LLM boundary."""

from pydantic import ValidationError

from ocr_pipeline.llm.models import (
    Accepted,
    GateResult,
    KeptAnswer,
    Rejected,
    RejectionKind,
    RemovedAnswer,
)


def validate_response(
    raw: str,
    requested: list[tuple[int, int]],
    answer: type[RemovedAnswer] | type[KeptAnswer] = RemovedAnswer,
) -> GateResult:
    """Validate the response from the LLM against `answer`: the removed-line
    model (M2-8) by default, or the kept-line one (M3-1, decision K-i)."""

    try:
        llm_answer = answer.model_validate_json(raw)

        llm_pairs_list = [
            (item.spread_number, item.line_number) for item in llm_answer.verdicts
        ]
        mismatch = _validate_lines_mismatch(llm_pairs_list, requested)
        if mismatch:
            return Rejected(RejectionKind.WRONG_LINES, mismatch, raw)
        return Accepted(llm_answer.verdicts)

    except ValidationError as e:
        error_type = RejectionKind.SCHEMA
        messages = []
        for error in e.errors():
            if error["type"] == "json_invalid":
                error_type = RejectionKind.UNPARSEABLE
            messages.append(error["msg"])
        return Rejected(error_type, "\n".join(messages), raw)


def _validate_lines_mismatch(
    llm_pairs: list[tuple[int, int]], requested_pairs: list[tuple[int, int]]
) -> str | None:
    llm_pairs_set = set(llm_pairs)
    requested_set = set(requested_pairs)
    # Rule 1: Check for duplicates
    if len(llm_pairs) != len(llm_pairs_set):
        return "LLM response contains duplicate pairs."

    # Rule 2: Check for missing pairs (requested, but not returned by LLM)
    missing_pairs = requested_set - llm_pairs_set
    if missing_pairs:
        return f"Missing required pairs: {missing_pairs}"

    # Rule 3: Check for wrong/extra pairs (returned by LLM, but never requested)
    wrong_pairs = llm_pairs_set - requested_set
    if wrong_pairs:
        return f"Unauthorized or wrong pairs returned: {wrong_pairs}"
    return None
