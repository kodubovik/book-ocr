"""Kept-line triage (M3-1): selection, decoys, batches, the prompt and the
K-f summary. No network: the model's replies are written by hand."""

import json
import random
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from ocr_pipeline import cli
from ocr_pipeline.assemble import LineRecord, write_lines
from ocr_pipeline.llm.kept import (
    GoldSpread,
    build_kept_batches,
    build_kept_messages,
    build_kept_report,
    decoy_pool,
    format_kept_summary,
    is_suspect,
    letter_share,
    select_suspects,
    summarise_kept,
)
from ocr_pipeline.llm.models import (
    Accepted,
    GateResult,
    KeepVerdict,
    KeptAnswer,
    KeptNoiseVerdict,
    Rejected,
    RejectionKind,
    ReviewVerdict,
)
from ocr_pipeline.llm.suspect import SuspectLine
from ocr_pipeline.llm.validator import validate_response


def rec(
    line: int,
    text: str,
    *,
    spread: int | None = 5,
    ocr: bool = True,
    score: float | None = 90.0,
    filtered: bool = False,
) -> LineRecord:
    return {
        "line": line,
        "spread": spread,
        "text": text,
        "ocr": ocr,
        "score": score,
        "status": "filtered" if filtered else "kept",
        "by": "noise_filter" if filtered else None,
        "rule": "short_fragment" if filtered else None,
    }


# Spread 5 as lines.json holds it, with OCR-like texts.
RECORDS = [
    rec(1, "", spread=None, ocr=False, score=None),
    rec(2, "## Spread 5", ocr=False, score=None),
    rec(3, "", ocr=False, score=None),
    rec(4, "A va", score=12.0, filtered=True),  # removed by the filter
    rec(5, "*e., :. » * NM", score=0.0),  # noise: score and letter share
    rec(6, "= t Compounds", score=35.7),  # noise: score only
    rec(7, "Representation of the network of parts.", score=91.0),
    rec(8, "4, ; 4 . — |", score=41.6),  # noise: letter share only
    rec(9, "", ocr=False, score=None),
    rec(10, "ae", score=30.0, filtered=True),  # removed by the filter
    rec(11, "respect to production and constitution in a recursive", score=1.9),
    rec(12, "network realized as a concrete unity in the space.", score=88.0),
    rec(13, "— — . . — — . .", score=None),  # punctuation only: no score
]


def test_letter_share() -> None:
    assert letter_share("4, ; 4 . — |") == 0.0
    assert letter_share("ab 1.") == 0.5
    assert letter_share("   ") == 0.0


@pytest.mark.parametrize(
    ("line", "expected"),
    [(5, True), (6, True), (7, False), (8, True), (11, True), (13, True)],
)
def test_the_selection_rule(line: int, expected: bool) -> None:
    assert is_suspect(RECORDS[line - 1]) is expected


def test_filtered_lines_headings_and_blanks_are_never_suspects() -> None:
    assert not any(is_suspect(RECORDS[n - 1]) for n in (1, 2, 3, 4, 9, 10))


def test_suspects_carry_two_note_lines_of_context_each_side() -> None:
    suspects = {s.line: s for s in select_suspects(RECORDS)}
    assert list(suspects) == [5, 6, 8, 11, 13]
    assert suspects[5] == SuspectLine(
        5,
        5,
        "*e., :. » * NM",
        before=("## Spread 5", ""),
        after=(
            "= t Compounds",
            "Representation of the network of parts.",
        ),
        score=0.0,
    )
    # filtered lines aren't in the note, so they aren't context either
    assert suspects[11].before == ("4, ; 4 . — |", "")


def test_the_last_line_has_less_context() -> None:
    last = select_suspects(RECORDS)[-1]
    assert (last.line, last.after, last.score) == (13, (), None)


def test_decoys_are_removed_lines_under_their_own_numbers() -> None:
    pool = {d.line: d for d in decoy_pool(RECORDS, random.Random(0))}
    assert sorted(pool) == [4, 10]
    decoy = pool[4]
    assert (decoy.text, decoy.score, decoy.decoy) == ("A va", 12.0, True)
    # context: a place among spread 5's kept lines, in note order
    kept = [r["text"] for r in RECORDS if r["status"] == "kept"]
    joined = list(decoy.before) + list(decoy.after)
    assert any(kept[i : i + len(joined)] == joined for i in range(len(kept)))
    assert len(decoy.after) == 2 or decoy.after == tuple(kept[-len(decoy.after) :])


def test_a_collapsed_blank_line_is_never_a_decoy() -> None:
    blank: LineRecord = {**rec(14, ""), "status": "filtered", "by": "collapse_blanks"}
    assert all(d.line != 14 for d in decoy_pool([*RECORDS, blank], random.Random(0)))


def test_batches_keep_note_order_and_hide_decoys() -> None:
    suspects = select_suspects(RECORDS)
    batches = build_kept_batches(
        suspects, RECORDS, batch_size=3, decoys_per_batch=1, seed=7
    )
    assert [len(b) for b in batches] == [4, 3]
    assert [s for b in batches for s in b if not s.decoy] == suspects
    assert sorted(s.line for b in batches for s in b if s.decoy) == [4, 10]
    keys = [s.key for b in batches for s in b]
    assert len(keys) == len(set(keys))  # one numbering: no id clashes (K-j)
    again = build_kept_batches(
        suspects, RECORDS, batch_size=3, decoys_per_batch=1, seed=7
    )
    assert again == batches


def test_too_few_removed_lines_for_the_decoys() -> None:
    with pytest.raises(ValueError, match="3 decoys wanted, only 2"):
        build_kept_batches(
            select_suspects(RECORDS), RECORDS, batch_size=5, decoys_per_batch=3, seed=0
        )


def test_the_prompt_shows_context_but_no_score_or_decoy_flag() -> None:
    batch = [select_suspects(RECORDS)[0], decoy_pool(RECORDS, random.Random(0))[0]]
    system, user = build_kept_messages(batch)
    assert '"KeepVerdict"' in system["content"]
    assert "Give no reason" in system["content"]
    lines = json.loads(user["content"])["lines"]
    assert set(lines[0]) == {"spread_number", "line_number", "before", "text", "after"}
    assert lines[0]["before"] == ["## Spread 5", ""]
    assert "decoy" not in user["content"] and "score" not in user["content"]


def test_the_gate_checks_kept_answers_with_the_kept_model() -> None:
    keys = [(5, 6)]
    keep = '{"verdicts":[{"spread_number":5,"line_number":6,"verdict":"keep"}]}'
    restore = keep.replace('"keep"', '"restore","reason":"x"')
    assert isinstance(validate_response(keep, keys, KeptAnswer), Accepted)
    result = validate_response(restore, keys, KeptAnswer)
    assert isinstance(result, Rejected) and result.kind == RejectionKind.SCHEMA
    # the removed-line model (the default) still refuses "keep"
    assert isinstance(validate_response(keep, keys), Rejected)


# The K-f summary on a gold spread: spread 5 with two labelled missed-noise
# lines, both selected. Batch 1 is answered, batch 2 is rejected.
GOLD = {5: GoldSpread(("*e., :. » * NM", "= t Compounds"), frozenset())}


def _batches_and_results(
    real_verdict: str, decoy_verdict: str
) -> tuple[list[list[SuspectLine]], list[GateResult]]:
    s = {x.line: x for x in select_suspects(RECORDS)}
    decoy = SuspectLine(5, 4, "A va", (), (), 12.0, True)
    batch_1 = [s[5], s[6], s[11], decoy]
    batch_2 = [s[8], s[13]]

    def v(line: int, verdict: str) -> Any:
        if verdict == "noise":
            return KeptNoiseVerdict(
                spread_number=5, line_number=line, verdict="noise", reason="garble"
            )
        if verdict == "keep":
            return KeepVerdict(spread_number=5, line_number=line, verdict="keep")
        return ReviewVerdict(
            spread_number=5, line_number=line, verdict="review", reason="?"
        )

    results: list[GateResult] = [
        Accepted(
            (v(5, "noise"), v(6, "review"), v(11, real_verdict), v(4, decoy_verdict))
        ),
        Rejected(RejectionKind.NO_REPLY, "no reply", ""),
    ]
    return [batch_1, batch_2], results


def test_summary_on_a_gold_spread_passes_when_nothing_real_is_called_noise() -> None:
    batches, results = _batches_and_results("keep", "noise")
    summary = summarise_kept(batches, results, RECORDS, GOLD)
    assert summary["verdicts"] == {"noise": 1, "review": 1, "keep": 1, "unanswered": 2}
    assert summary["decoys"] == {"noise": 1}
    gold = summary["gold"]
    # the filter removed 2 noise lines; 2 more were missed; 1 is now caught
    assert (gold["noise_lines"], gold["flagged"], gold["caught"]) == (4, 2, 1)
    assert (gold["recall_before"], gold["recall_after"]) == (0.5, 0.75)
    assert summary["checks"] == {
        "recall_up": True,
        "no_real_line_judged_noise": True,
        "no_decoy_kept": True,
    }


def test_a_real_line_judged_noise_or_a_kept_decoy_fails_the_checks() -> None:
    batches, results = _batches_and_results("noise", "keep")
    summary = summarise_kept(batches, results, RECORDS, GOLD)
    assert summary["gold"]["real_judged_noise"] == [
        "respect to production and constitution in a recursive"
    ]
    assert summary["checks"]["no_real_line_judged_noise"] is False
    assert summary["checks"]["no_decoy_kept"] is False
    text = format_kept_summary(summary)
    assert "FAILED: no_real_line_judged_noise, no_decoy_kept" in text
    assert "recall 50.0% → 75.0%" in text


def test_without_gold_there_are_counts_only() -> None:
    batches, results = _batches_and_results("keep", "noise")
    summary = summarise_kept(batches, results, RECORDS, {})
    assert "gold" not in summary
    assert summary["checks"] == {"no_decoy_kept": True}


def test_the_report_keeps_each_batch_with_its_lines_and_usage() -> None:
    batches, results = _batches_and_results("keep", "noise")
    report = build_kept_report(batches, results, RECORDS, GOLD, {"kept": True})
    first = report["batches"][0]
    assert first["status"] == "accepted"
    assert first["lines"][3]["decoy"] is True
    assert first["usage"] == {} and report["usage"] == {}


def _completion(content: str, prompt: int, completion: int) -> dict[str, object]:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        },
    }


def test_llm_eval_kept_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`llm-eval --kept` on a note with lines.json, against a fake server
    that answers every line `keep` and reports 100 + 10 tokens a call."""
    note = tmp_path / "note.md"
    note.write_text("\n".join(r["text"] for r in RECORDS if r["status"] == "kept"))
    write_lines(note, RECORDS)

    def handler(request: httpx.Request) -> httpx.Response:
        lines = json.loads(json.loads(request.content)["messages"][1]["content"])
        verdicts = [
            {"spread_number": x["spread_number"], "line_number": x["line_number"],
             "verdict": "keep"}
            for x in lines["lines"]
        ]  # fmt: skip
        return httpx.Response(
            200, json=_completion(json.dumps({"verdicts": verdicts}), 100, 10)
        )

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
    out_dir = tmp_path / "runs"
    monkeypatch.setattr(
        sys,
        "argv",
        ["ocr-pipeline", "llm-eval", str(note), "--provider", "deepseek", "--kept",
         "--batch-size", "3", "--decoys-per-batch", "1", "--out-dir", str(out_dir)],
    )  # fmt: skip
    monkeypatch.setattr(cli, "load_gold", lambda *_: GOLD)
    cli.main()
    out = capsys.readouterr().out
    assert "2 batches" in out
    assert "decoys    0/2 noise (keep 2)" in out
    assert "FAILED: recall_up, no_decoy_kept" in out
    assert "tokens    prompt 200, completion 20, total 220" in out
    [path] = out_dir.glob("*-kept-deepseek-deepseek-chat.json")
    report = json.loads(path.read_text())
    assert report["settings"]["kept"] is True
    assert report["usage"] == {
        "prompt_tokens": 200, "completion_tokens": 20, "total_tokens": 220
    }  # fmt: skip
    assert [b["usage"]["total_tokens"] for b in report["batches"]] == [110, 110]


def test_a_gold_spread_is_only_scored_when_all_its_suspects_were_sent() -> None:
    """A --limit run that stops part-way through spread 5 mustn't report
    recall for it (the 2026-11-26 run showed 47.1% → 88.2% that way)."""
    batches, results = _batches_and_results("keep", "noise")
    summary = summarise_kept(batches[:1], results[:1], RECORDS, GOLD)
    assert "gold" not in summary
    assert summary["gold_not_scored"] == [5]
    assert "recall_up" not in summary["checks"]
    assert "not scored, not all their lines sent: spreads 5" in format_kept_summary(
        summary
    )


def test_the_prompt_calls_page_numbers_and_running_heads_noise() -> None:
    """Two decoys, `BIBLIOGRAPHY 139` and `141`, came back `keep` on
    2026-11-26: the prompt didn't say what noise is."""
    system, _ = build_kept_messages(select_suspects(RECORDS)[:1])
    assert "page numbers on their own" in system["content"]
    assert "running heads" in system["content"]


def test_decoys_come_only_from_rules_with_no_known_real_text_hit() -> None:
    """KT-1: `GLOSSARY 138` was a real TOC entry removed by rule 4."""
    toc: LineRecord = {**rec(14, "GLOSSARY 138", filtered=True)}
    toc["rule"] = "head_with_page_marker"
    pool = decoy_pool([*RECORDS, toc], random.Random(0))
    assert sorted(d.line for d in pool) == [4, 10]
