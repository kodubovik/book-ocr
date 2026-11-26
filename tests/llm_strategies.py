"""Hypothesis input generators for the LLM gate (`validate_response`).

These build inputs only: they make no claims. The properties that use them live
in `test_llm_validator_properties.py`. Import with:

    from llm_strategies import requested_ids, valid_answers, ...

Every generated answer uses the real field names, so a valid one parses into
`RemovedAnswer`. Examples of what each strategy draws are in the docstrings.
"""

import json
from typing import Any

from hypothesis import strategies as st

Verdict = dict[str, Any]
LineId = tuple[int, int]

# Small numbers, so collisions (duplicates, swaps) actually happen.
line_ids: st.SearchStrategy[LineId] = st.tuples(
    st.integers(min_value=1, max_value=50),  # spread_number
    st.integers(min_value=1, max_value=60),  # line_number
)
"""One line id, e.g. `(5, 10)`."""

requested_ids: st.SearchStrategy[list[LineId]] = st.lists(
    line_ids, min_size=1, max_size=8, unique=True
)
"""What the request asked about: distinct ids, e.g. `[(5, 10), (5, 11)]`."""

# A reason the model gives: any text with at least one non-space character.
reasons: st.SearchStrategy[str] = st.text(min_size=1, max_size=40).filter(
    lambda s: s.strip() != ""
)


@st.composite
def verdict_for(draw: st.DrawFn, line: LineId) -> Verdict:
    """A valid verdict for one line, as a dict. For `(5, 11)`, one of:

    {"spread_number": 5, "line_number": 11, "verdict": "noise"}
    {"spread_number": 5, "line_number": 11, "verdict": "restore", "reason": "x"}
    {"spread_number": 5, "line_number": 11, "verdict": "review", "reason": "x"}
    """
    spread, number = line
    verdict: Verdict = {"spread_number": spread, "line_number": number}
    kind = draw(st.sampled_from(["noise", "restore", "review"]))
    verdict["verdict"] = kind
    if kind != "noise":
        verdict["reason"] = draw(reasons)
    return verdict


@st.composite
def verdicts_for(draw: st.DrawFn, requested: list[LineId]) -> list[Verdict]:
    """One valid verdict per requested line, in a shuffled order."""
    verdicts = [draw(verdict_for(line)) for line in requested]
    return draw(st.permutations(verdicts))


@st.composite
def as_raw(draw: st.DrawFn, verdicts: list[Verdict]) -> str:
    """The text a model would send for these verdicts: `{"verdicts": [...]}`,
    compact or indented, with or without whitespace around it."""
    indent = draw(st.sampled_from([None, 1, 2, 4]))
    text = json.dumps({"verdicts": verdicts}, indent=indent, ensure_ascii=False)
    around = st.sampled_from(["", " ", "\n", "\n\n  "])
    return draw(around) + text + draw(around)


@st.composite
def valid_answers(draw: st.DrawFn) -> tuple[str, list[LineId]]:
    """A request and a correct answer to it: `(raw, requested)`, e.g.

    ('{"verdicts": [{"spread_number": 5, "line_number": 11, "verdict": "noise"},
       {"spread_number": 5, "line_number": 10, "verdict": "review",
        "reason": "0"}]}',
     [(5, 10), (5, 11)])
    """
    requested = draw(requested_ids)
    verdicts = draw(verdicts_for(requested))
    return draw(as_raw(verdicts)), requested


# --- Nearly valid: a correct answer with one thing broken ------------------
# Each is (raw, requested). They come with no expected outcome: which
# rejection each one should get is the property's job, not the generator's.


@st.composite
def truncated_answers(draw: st.DrawFn) -> tuple[str, list[LineId]]:
    """A valid answer cut off somewhere, as a model hitting its token limit
    would send it: `'{"verdicts": [{"spread_number": 5, "li'`."""
    raw, requested = draw(valid_answers())
    cut = draw(st.integers(min_value=0, max_value=len(raw.rstrip()) - 1))
    return raw[:cut], requested


@st.composite
def wrong_line_answers(draw: st.DrawFn) -> tuple[str, list[LineId]]:
    """Well-formed verdicts, but not for exactly the requested lines: one
    line dropped, duplicated, or swapped for one nobody asked about."""
    requested = draw(requested_ids)
    verdicts = draw(verdicts_for(requested))
    change = draw(st.sampled_from(["drop", "duplicate", "unrequested"]))
    i = draw(st.integers(min_value=0, max_value=len(verdicts) - 1))
    if change == "drop":
        del verdicts[i]
    elif change == "duplicate":
        verdicts.append(dict(verdicts[i]))
    else:
        extra = draw(line_ids.filter(lambda line: line not in requested))
        verdicts[i] = draw(verdict_for(extra))
    return draw(as_raw(verdicts)), requested


@st.composite
def wrong_shape_answers(draw: st.DrawFn) -> tuple[str, list[LineId]]:
    """Valid JSON with one verdict made invalid: a field removed, an unknown
    verdict, an extra field, a blank reason, or a number sent as text."""
    requested = draw(requested_ids)
    verdicts = draw(verdicts_for(requested))
    v = verdicts[draw(st.integers(min_value=0, max_value=len(verdicts) - 1))]
    change = draw(
        st.sampled_from(
            ["drop_field", "unknown_verdict", "extra_field", "blank_reason", "as_text"]
        )
    )
    if change == "drop_field":
        del v[draw(st.sampled_from(sorted(v)))]
    elif change == "unknown_verdict":
        v["verdict"] = draw(st.sampled_from(["keep", "Noise", "", "success"]))
    elif change == "extra_field":
        v["confidence"] = 0.9
    elif change == "blank_reason":
        v["verdict"], v["reason"] = "restore", draw(st.sampled_from(["", " ", "\n"]))
    else:
        v["line_number"] = str(v["line_number"])
    return draw(as_raw(verdicts)), requested


# --- Anything at all -------------------------------------------------------

json_values: st.SearchStrategy[Any] = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | st.text(max_size=10),
    lambda inner: (
        st.lists(inner, max_size=4)
        | st.dictionaries(st.text(max_size=10), inner, max_size=4)
    ),
    max_leaves=10,
)
"""Any JSON value: `null`, `[1, "a"]`, `{"verdicts": {"x": false}}`, ..."""

any_raw: st.SearchStrategy[str] = st.one_of(
    st.text(),
    json_values.map(json.dumps),
    st.dictionaries(st.just("verdicts"), json_values, min_size=1).map(json.dumps),
    valid_answers().map(lambda pair: pair[0]),
    truncated_answers().map(lambda pair: pair[0]),
    wrong_line_answers().map(lambda pair: pair[0]),
    wrong_shape_answers().map(lambda pair: pair[0]),
)
"""Any string a model could send back: random text, random JSON, a
`{"verdicts": ...}` with anything inside, and all the answers above."""
