"""`audit` (M3-3): the graph end to end with a fake judge and a fake person
(no network, no terminal).

The acceptance checks (review.md, M3-3 brief item 4): 1 stop and resume at a
question, 2 `keep` stays and `remove` is recorded `by="human"`, 3 decoys are
never asked, 4 inputs unchanged, 6 `fix`, 7 no `remove` skips `apply`.
Check 5 (the real run) is your `--from-run` replay, not a unit test. Plus:
resume after a crash makes no second call, a failed batch task re-runs alone,
`route` agrees with what `review` asks, the terminal prompt.
"""

import asyncio
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ocr_pipeline.assemble import (
    LineRecord,
    lines_path,
    read_lines,
    record_path,
    render,
    write_lines,
    write_removal_record,
)
from ocr_pipeline.graph import nodes
from ocr_pipeline.graph.nodes import (
    Question,
    audited_path,
    route,
    run_file_path,
    to_ask,
)
from ocr_pipeline.graph.run import audit, format_question, run_settings, terminal_ask
from ocr_pipeline.graph.state import ReviewAnswer
from ocr_pipeline.llm.kept import KeptBatch, build_kept_report
from ocr_pipeline.llm.models import (
    Accepted,
    GateResult,
    KeepVerdict,
    KeptNoiseVerdict,
    Rejected,
    RejectionKind,
    ReviewVerdict,
)
from ocr_pipeline.llm.suspect import SuspectLine

DECOY_TEXT = "~ ~ ~"
DECOY_TEXTS = {DECOY_TEXT, "| | |"}


def rec(
    line: int,
    text: str,
    *,
    score: float | None = 90.0,
    spread: int | None = 1,
    filtered: bool = False,
) -> LineRecord:
    return {
        "line": line,
        "spread": spread,
        "text": text,
        "ocr": spread is not None and not text.startswith("##"),
        "score": score,
        "status": "filtered" if filtered else "kept",
        "by": "noise_filter" if filtered else None,
        "rule": "symbols" if filtered else None,
    }


def records() -> list[LineRecord]:
    """Two spreads. Suspects (score < 40): NOISE*, REVIEW*, KEEP*. Two removed
    symbol lines per spread, the decoy pool."""
    out: list[LineRecord] = [rec(1, "# Book", spread=None)]
    n = 1
    for spread in (1, 2):
        rows: list[tuple[str, float | None, bool]] = [
            (f"## Spread {spread}", None, False),
            (f"Real prose {spread}a", 90.0, False),
            (f"NOISE {spread} qz", 10.0, False),
            (f"REVIEW {spread} maybe", 20.0, False),
            (DECOY_TEXT, None, True),
            ("| | |", None, True),
            (f"KEEP {spread} odd", 30.0, False),
            (f"Real prose {spread}b", 95.0, False),
        ]
        for text, score, filtered in rows:
            n += 1
            out.append(rec(n, text, score=score, spread=spread, filtered=filtered))
    return out


@pytest.fixture
def note(tmp_path: Path) -> Path:
    path = tmp_path / "book.md"
    recs = records()
    path.write_text(render(recs))
    write_lines(path, recs)
    removed = [
        {k: r[k] for k in ("spread", "line", "text", "by", "rule", "score")}
        for r in recs
        if r["status"] == "filtered"
    ]
    write_removal_record(path, "run", removed, append=False)
    return path


def verdict_for(line: SuspectLine) -> Any:
    key = {"spread_number": line.spread, "line_number": line.line}
    if line.text.startswith("NOISE") or line.text in DECOY_TEXTS:
        return KeptNoiseVerdict(**key, verdict="noise", reason=f"junk {line.line}")
    if line.text.startswith("REVIEW"):
        return ReviewVerdict(**key, verdict="review", reason="unsure")
    return KeepVerdict(**key, verdict="keep")


class FakeJudge:
    """Answers by text; counts calls per batch (by its first line)."""

    def __init__(self, fail: Callable[[KeptBatch], bool] = lambda b: False) -> None:
        self.calls: Counter[int] = Counter()
        self.fail = fail

    async def __call__(self, batch: KeptBatch) -> GateResult:
        self.calls[batch[0].line] += 1
        if self.fail(batch):
            await asyncio.sleep(0.05)  # crash after the other batches finished
            raise RuntimeError("simulated crash")
        return Accepted(tuple(verdict_for(line) for line in batch))


class Person:
    """Answers by the line's text, first matching prefix wins (default:
    NOISE → remove, anything else → keep). Stops (returns None) once it has
    answered `stop_after` questions. Records what it was asked."""

    def __init__(
        self,
        answers: dict[str, ReviewAnswer] | None = None,
        stop_after: int | None = None,
    ) -> None:
        default: dict[str, ReviewAnswer] = {"NOISE": "remove"}
        self.answers = answers if answers is not None else default
        self.stop_after = stop_after
        self.asked: list[Question] = []

    def __call__(self, q: Question) -> ReviewAnswer | None:
        if self.stop_after is not None and len(self.asked) >= self.stop_after:
            return None
        self.asked.append(q)
        for prefix, answer in self.answers.items():
            if q["text"].startswith(prefix):
                return answer
        return "keep"

    @property
    def lines(self) -> list[int]:
        return [q["line"] for q in self.asked]


def start(
    note: Path, tmp_path: Path, judge: Any, ask: Any = None, **kw: Any
) -> tuple[str, list[str]]:
    settings = run_settings(
        note,
        provider=None,
        model=None,
        concurrency=None,
        timeout_s=None,
        batch_size=kw.pop("batch_size", 2),
        decoys_per_batch=kw.pop("decoys_per_batch", 1),
        seed=0,
        limit=None,
        gold_dir=tmp_path / "no-gold",
        out_dir=tmp_path / "llm_runs",
        from_run=kw.pop("from_run", None),
    )
    printed: list[str] = []
    run_id = asyncio.run(
        audit(
            tmp_path / "audit.sqlite",
            settings=settings,
            judge=judge,
            ask=ask or Person(),
            out=printed.append,
        )
    )
    return run_id, printed


def resume(tmp_path: Path, run_id: str, judge: Any, ask: Any = None) -> list[str]:
    printed: list[str] = []
    asyncio.run(
        audit(
            tmp_path / "audit.sqlite",
            resume=run_id,
            judge=judge,
            ask=ask or Person(),
            out=printed.append,
        )
    )
    return printed


def outputs(note: Path) -> dict[str, Any]:
    """The audited files, without the fields that differ per run."""
    out = audited_path(note)
    removed = json.loads(record_path(out).read_text())
    for run in removed["runs"]:
        run.pop("date")
    return {
        "md": out.read_bytes(),
        "lines": lines_path(out).read_bytes(),
        "removed": removed,
        "run": run_file(note),
    }


def run_file(note: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(run_file_path(note).read_text())
    for key in ("run_id", "date", "report", "settings"):
        data.pop(key)
    return data


def inputs(note: Path) -> list[bytes]:
    return [p.read_bytes() for p in (note, lines_path(note), record_path(note))]


def audited_record(note: Path, line: int) -> LineRecord:
    return next(r for r in read_lines(audited_path(note)) if r["line"] == line)


# Lines of the fixture: NOISE 1 qz = 4, REVIEW 1 maybe = 5, KEEP 1 odd = 8,
# NOISE 2 qz = 12, REVIEW 2 maybe = 13, KEEP 2 odd = 16
ASKED = [4, 5, 12, 13]


# --- acceptance checks ---


def test_check1_stop_after_the_3rd_answer_and_resume(
    note: Path, tmp_path: Path
) -> None:
    judge = FakeJudge()
    first = Person(stop_after=3)
    run_id, printed = start(note, tmp_path, judge, first)
    assert first.lines == ASKED[:3]
    assert printed[-1].startswith("stopped; continue with:")
    assert not run_file_path(note).exists()
    calls = sum(judge.calls.values())

    second = Person()
    printed = resume(tmp_path, run_id, judge, second)
    assert second.lines == [13]  # the 4th line, and only it
    assert sum(judge.calls.values()) == calls  # no batch judged again
    answers = run_file(note)["answers"]
    assert [(a["line"], a["answer"]) for a in answers] == [
        (4, "remove"),
        (5, "keep"),
        (12, "remove"),
        (13, "keep"),
    ]


def test_check1_resume_at_once_after_the_first_question(
    note: Path, tmp_path: Path
) -> None:
    """Stopping before any answer: resume asks the 1st line again."""
    run_id, _ = start(note, tmp_path, FakeJudge(), Person(stop_after=0))
    person = Person()
    resume(tmp_path, run_id, FakeJudge(), person)
    assert person.lines == ASKED


def test_check2_keep_stays_remove_is_recorded_by_human(
    note: Path, tmp_path: Path
) -> None:
    person = Person()
    _, printed = start(note, tmp_path, FakeJudge(), person)
    assert person.lines == ASKED  # KEEP lines are never asked
    text = audited_path(note).read_text()
    assert "NOISE" not in text
    assert "REVIEW 1 maybe" in text and "KEEP 2 odd" in text
    runs = json.loads(record_path(audited_path(note)).read_text())["runs"]
    assert [r["command"] for r in runs] == ["run", "audit"]
    assert [(r["text"], r["by"], r["rule"]) for r in runs[-1]["removed"]] == [
        ("NOISE 1 qz", "human", None),
        ("NOISE 2 qz", "human", None),
    ]
    assert audited_record(note, 4)["by"] == "human"
    first = run_file(note)["answers"][0]
    assert first == {
        "spread": 1,
        "line": 4,
        "text": "NOISE 1 qz",
        "verdict": "noise",
        "reason": "junk 4",
        "answer": "remove",
    }
    assert "answered  4 lines: remove 2 · keep 2 · fix 0" in printed
    assert "removed   2 lines" in "\n".join(printed)


def test_check3_decoys_are_never_asked(note: Path, tmp_path: Path) -> None:
    """Decoys come back `noise` here; they're removed lines already."""
    person = Person()
    _, printed = start(note, tmp_path, FakeJudge(), person)
    assert not DECOY_TEXTS & {q["text"] for q in person.asked}
    llm = json.loads(record_path(audited_path(note)).read_text())["runs"][-1]
    assert not DECOY_TEXTS & {r["text"] for r in llm["removed"]}
    assert "decoys    3/3 noise" in "\n".join(printed)


def test_check4_input_files_stay_byte_identical(note: Path, tmp_path: Path) -> None:
    before = inputs(note)
    start(note, tmp_path, FakeJudge())
    assert inputs(note) == before


def test_check6_fix_stays_and_is_listed(note: Path, tmp_path: Path) -> None:
    person = Person({"NOISE 1": "fix", "NOISE": "remove"})
    _, printed = start(note, tmp_path, FakeJudge(), person)
    assert "NOISE 1 qz" in audited_path(note).read_text()
    record = audited_record(note, 4)
    assert (record["status"], record["by"]) == ("kept", None)
    runs = json.loads(record_path(audited_path(note)).read_text())["runs"]
    assert "NOISE 1 qz" not in {r["text"] for r in runs[-1]["removed"]}
    fix = run_file(note)["fix"]
    assert [(f["line"], f["verdict"], f["reason"]) for f in fix] == [
        (4, "noise", "junk 4")
    ]
    assert "  fix     s1 l4 'NOISE 1 qz'" in printed


def test_check7_no_remove_skips_apply(
    note: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def never(*args: Any) -> None:
        raise AssertionError("apply ran")

    monkeypatch.setattr(nodes, "write_audited", never)
    person = Person({})  # everything `keep`
    _, printed = start(note, tmp_path, FakeJudge(), person)
    assert person.lines == ASKED
    assert not audited_path(note).exists()
    assert not lines_path(audited_path(note)).exists()
    assert not record_path(audited_path(note)).exists()
    data = run_file(note)
    assert [a["answer"] for a in data["answers"]] == ["keep"] * 4
    assert data["fix"] == []
    assert "removed   nothing" in "\n".join(printed)


def test_check7_a_bypass_deletes_an_earlier_runs_audited_files(
    note: Path, tmp_path: Path
) -> None:
    """AU-7: the audited files and the run file always come from one run."""
    start(note, tmp_path, FakeJudge())  # removes lines: audited files written
    assert audited_path(note).exists()
    before = inputs(note)
    _, printed = start(note, tmp_path, FakeJudge(), Person({}))  # all `keep`
    assert not audited_path(note).exists()
    assert not lines_path(audited_path(note)).exists()
    assert not record_path(audited_path(note)).exists()
    assert inputs(note) == before
    assert any("deleted 3 audited files" in p for p in printed)


# --- the design's own tests ---


def test_two_runs_give_the_same_files(note: Path, tmp_path: Path) -> None:
    start(note, tmp_path, FakeJudge())
    first = outputs(note)
    start(note, tmp_path, FakeJudge())
    assert outputs(note) == first


def test_resume_after_a_crash_asks_nothing_and_calls_nothing(
    note: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start(note, tmp_path / "clean", FakeJudge())
    clean = outputs(note)
    audited_path(note).unlink()

    real = nodes.write_audited

    def crash(*args: Any, **kw: Any) -> None:
        raise RuntimeError("stopped in apply")

    monkeypatch.setattr(nodes, "write_audited", crash)
    judge = FakeJudge()
    with pytest.raises(RuntimeError, match="stopped in apply"):
        start(note, tmp_path, judge)
    calls = sum(judge.calls.values())
    assert calls > 0 and not audited_path(note).exists()

    monkeypatch.setattr(nodes, "write_audited", real)
    person = Person()
    printed = resume(tmp_path, _last_run_id(tmp_path), judge, person)
    assert sum(judge.calls.values()) == calls  # no batch judged again
    assert person.asked == []  # the answers are in the checkpoint
    assert outputs(note) == clean
    assert "(resumed)" in printed[0]


def _last_run_id(tmp_path: Path) -> str:
    import sqlite3

    with sqlite3.connect(tmp_path / "audit.sqlite") as conn:
        (run_id,) = conn.execute(
            "SELECT run_id FROM audit_runs ORDER BY run_id DESC LIMIT 1"
        ).fetchone()
    return str(run_id)


def test_a_failed_batch_task_reruns_alone(note: Path, tmp_path: Path) -> None:
    """G-a: the batches that finished keep their results in the checkpoint.
    Measured 2026-11-30: a crash cancels the batches still running, and those
    run again too; only finished ones are kept. So the failing batch here
    crashes last."""
    crashed: set[int] = set()

    def fail_once(batch: KeptBatch) -> bool:
        if any(line.text == "NOISE 2 qz" for line in batch) and not crashed:
            crashed.add(batch[0].line)
            return True
        return False

    judge = FakeJudge(fail_once)
    with pytest.raises(RuntimeError, match="simulated crash"):
        start(note, tmp_path, judge)
    first = dict(judge.calls)
    assert len(first) >= 3  # several batches ran in that step
    resume(tmp_path, _last_run_id(tmp_path), judge)
    again = judge.calls - Counter(first)
    assert dict(again) == {next(iter(crashed)): 1}


def _state(verdicts: dict[str, str], decoy: str | None = None) -> Any:
    lines = [
        SuspectLine(1, n, text, (), (), 10.0, text == decoy)
        for n, text in enumerate(verdicts, 1)
    ]
    answers = []
    for line in lines:
        v = verdicts[line.text]
        key = {"spread_number": 1, "line_number": line.line}
        answers.append(
            KeptNoiseVerdict(**key, verdict="noise", reason="r")
            if v == "noise"
            else ReviewVerdict(**key, verdict="review", reason="r")
            if v == "review"
            else KeepVerdict(**key, verdict="keep")
        )
    keys = [line.key for line in lines]
    return {"batches": [lines], "results": [(keys, Accepted(tuple(answers)))]}


@pytest.mark.parametrize(
    ("verdicts", "decoy"),
    [
        ({"a": "keep"}, None),
        ({"a": "noise", "b": "keep"}, None),
        ({"a": "review"}, None),
        ({"a": "noise", "b": "review", "c": "keep"}, None),
        ({"a": "noise", "b": "keep"}, "a"),  # only a decoy is noise
        ({"a": "review", "b": "keep"}, "a"),
    ],
)
def test_route_sends_to_review_whatever_review_would_ask(
    verdicts: dict[str, str], decoy: str | None
) -> None:
    """Route can't see decoys, so it may send the run to `review` with
    nothing to ask: that's allowed. The reverse isn't."""
    state = _state(verdicts, decoy)
    nxt = route(state).goto
    if to_ask(state):
        assert nxt == "review"
    if not set(verdicts.values()) & {"noise", "review"}:
        assert nxt == "report"
    assert all(not line.decoy for line, _, _ in to_ask(state))


def test_no_noise_asks_nothing_and_writes_only_the_run_file(
    note: Path, tmp_path: Path
) -> None:
    class KeepAll(FakeJudge):
        async def __call__(self, batch: KeptBatch) -> GateResult:
            keys = [{"spread_number": b.spread, "line_number": b.line} for b in batch]
            return Accepted(tuple(KeepVerdict(**k, verdict="keep") for k in keys))

    person = Person()
    _, printed = start(note, tmp_path, KeepAll(), person)
    assert person.asked == []
    assert not audited_path(note).exists()
    assert run_file(note)["answers"] == []
    assert "removed   nothing" in "\n".join(printed)


def test_a_wrong_answer_is_refused(note: Path, tmp_path: Path) -> None:
    """The `Literal` isn't checked at run time, so `review` checks it."""
    with pytest.raises(ValueError, match="not an answer: 'skip'"):
        start(note, tmp_path, FakeJudge(), lambda q: "skip")


def test_a_rejected_batch_is_listed_and_skipped(note: Path, tmp_path: Path) -> None:
    class RejectOne(FakeJudge):
        async def __call__(self, batch: KeptBatch) -> GateResult:
            if any(line.text == "NOISE 1 qz" for line in batch):
                return Rejected(RejectionKind.NO_REPLY, "no reply", "")
            return await super().__call__(batch)

    person = Person()
    _, printed = start(note, tmp_path, RejectOne(), person)
    assert 4 not in person.lines
    text = audited_path(note).read_text()
    assert "NOISE 1 qz" in text and "NOISE 2 qz" not in text
    assert any(p.startswith("skipped   batch") for p in printed)


def test_from_run_replays_a_saved_report(note: Path, tmp_path: Path) -> None:
    """`--from-run`: the report's batches and answers, no judge call."""
    recs = records()
    batch = [
        SuspectLine(1, 4, "NOISE 1 qz", ("a",), ("b",), 10.0),
        SuspectLine(1, 5, "REVIEW 1 maybe", (), (), 20.0),
    ]
    result = Accepted(tuple(verdict_for(line) for line in batch))
    report = build_kept_report([batch], [result], recs, {}, {"kept": True})
    report["settings"].update(provider="deepseek", model="deepseek-chat")
    saved = tmp_path / "saved.json"
    saved.write_text(json.dumps(report))

    person = Person()
    _, printed = start(note, tmp_path, None, person, from_run=saved)
    assert person.lines == [4, 5]
    assert person.asked[0]["before"] == ["a"]
    data = json.loads(run_file_path(note).read_text())
    assert [a["text"] for a in data["answers"] if a["answer"] == "remove"] == [
        "NOISE 1 qz"
    ]
    assert data["report"] == str(saved)
    assert "NOISE 2 qz" in audited_path(note).read_text()  # not in the report
    assert any(p.startswith("replayed:") for p in printed)


def test_resuming_a_finished_run_says_so(note: Path, tmp_path: Path) -> None:
    run_id, _ = start(note, tmp_path, FakeJudge())
    assert resume(tmp_path, run_id, FakeJudge()) == [
        f"run {run_id} has already finished"
    ]


# --- the terminal prompt ---

QUESTION = Question(
    number=12,
    total=68,
    spread=65,
    line=5131,
    text="f Self-reproduction. Self-reproduction takes place when a unity produces",
    before=["", "DIVERSITY OF SYSTEMS 10)"],
    after=["; another one with a similar organization to its own, through a process"],
    verdict="noise",
    reason="Running head with page number",
)


def test_the_question_shows_the_line_its_context_and_the_verdict() -> None:
    text = format_question(QUESTION)
    assert text.splitlines()[0] == "[12/68] spread 65, line 5131"
    assert "  >>  f Self-reproduction." in text
    assert "DIVERSITY OF SYSTEMS 10)" in text
    assert text.endswith("model: noise: Running head with page number")


@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        (["r"], "remove"),
        (["Keep"], "keep"),
        ([" f "], "fix"),
        (["skip", "x", "remove"], "remove"),  # asked again until it's valid
        (["q"], None),
        ([], None),  # Ctrl-D
    ],
)
def test_terminal_ask(typed: list[str], expected: str | None) -> None:
    feed = iter(typed)

    def read(prompt: str) -> str:
        try:
            return next(feed)
        except StopIteration:
            raise EOFError from None

    printed: list[str] = []
    assert terminal_ask(read, printed.append)(QUESTION) == expected
