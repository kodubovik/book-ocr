"""M3-2 `audit`: the graph end to end with a fake judge (no network).

The acceptance checks (review.md, M3-2 brief item 4): 2 inputs unchanged,
3 resume without a second call, 4 `review`/`keep` stay and applied lines are
recorded with their reason, 5 idempotent. Check 1 (the real numbers) is a
recorded `--from-run` run, not a unit test. Plus: decoys are never applied or
listed, route/apply/review agree on G-c, a failed batch task re-runs alone.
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
    record_path,
    render,
    write_lines,
    write_removal_record,
)
from ocr_pipeline.graph import nodes
from ocr_pipeline.graph.nodes import audited_path, judged, route, run_file_path
from ocr_pipeline.graph.run import audit, run_settings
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


def start(note: Path, tmp_path: Path, judge: Any, **kw: Any) -> tuple[str, list[str]]:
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
            out=printed.append,
        )
    )
    return run_id, printed


def resume(tmp_path: Path, run_id: str, judge: Any) -> list[str]:
    printed: list[str] = []
    asyncio.run(
        audit(tmp_path / "audit.sqlite", resume=run_id, judge=judge, out=printed.append)
    )
    return printed


def outputs(note: Path) -> dict[str, Any]:
    """The audited files, without the fields that differ per run."""
    out = audited_path(note)
    removed = json.loads(record_path(out).read_text())
    for run in removed["runs"]:
        run.pop("date")
    run_file = json.loads(run_file_path(note).read_text())
    for key in ("run_id", "date", "report", "settings"):
        run_file.pop(key)
    return {
        "md": out.read_bytes(),
        "lines": lines_path(out).read_bytes(),
        "removed": removed,
        "run": run_file,
    }


def inputs(note: Path) -> list[bytes]:
    return [p.read_bytes() for p in (note, lines_path(note), record_path(note))]


# --- acceptance checks ---


def test_check2_input_files_stay_byte_identical(note: Path, tmp_path: Path) -> None:
    before = inputs(note)
    start(note, tmp_path, FakeJudge())
    assert inputs(note) == before


def test_check4_noise_is_applied_review_and_keep_stay(
    note: Path, tmp_path: Path
) -> None:
    _, printed = start(note, tmp_path, FakeJudge())
    text = audited_path(note).read_text()
    assert "NOISE" not in text
    assert "REVIEW 1 maybe" in text and "KEEP 2 odd" in text
    runs = json.loads(record_path(audited_path(note)).read_text())["runs"]
    assert [r["command"] for r in runs] == ["run", "audit"]
    llm = runs[-1]["removed"]
    assert [(r["text"], r["by"], r["rule"]) for r in llm] == [
        ("NOISE 1 qz", "llm", None),
        ("NOISE 2 qz", "llm", None),
    ]
    applied = json.loads(run_file_path(note).read_text())["applied"]
    assert [(a["line"], a["reason"]) for a in applied] == [
        (4, "junk 4"),
        (12, "junk 12"),
    ]
    assert "applied   2 lines" in "\n".join(printed)
    assert "review    2 lines" in "\n".join(printed)


def test_check5_two_runs_give_the_same_files(note: Path, tmp_path: Path) -> None:
    start(note, tmp_path, FakeJudge())
    first = outputs(note)
    start(note, tmp_path, FakeJudge())
    assert outputs(note) == first


def test_check3_resume_after_a_stop_makes_no_second_call(
    note: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start(note, tmp_path / "clean", FakeJudge())
    clean = outputs(note)
    audited_path(note).unlink()

    real = nodes.write_audited

    def crash(*args: Any) -> None:
        raise RuntimeError("stopped after evaluate")

    monkeypatch.setattr(nodes, "write_audited", crash)
    judge = FakeJudge()
    with pytest.raises(RuntimeError, match="stopped after evaluate"):
        start(note, tmp_path, judge)
    calls = sum(judge.calls.values())
    assert calls > 0 and not audited_path(note).exists()

    monkeypatch.setattr(nodes, "write_audited", real)
    run_id = _last_run_id(tmp_path)
    printed = resume(tmp_path, run_id, judge)
    assert sum(judge.calls.values()) == calls  # no batch judged again
    assert outputs(note) == clean
    assert "(resumed)" in printed[0]


def _last_run_id(tmp_path: Path) -> str:
    import sqlite3

    with sqlite3.connect(tmp_path / "audit.sqlite") as conn:
        (run_id,) = conn.execute(
            "SELECT run_id FROM audit_runs ORDER BY run_id DESC LIMIT 1"
        ).fetchone()
    return str(run_id)


# --- the design's own tests ---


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


def test_decoys_are_never_applied_or_listed(note: Path, tmp_path: Path) -> None:
    """Decoys come back `noise` here; they're removed lines already."""
    _, printed = start(note, tmp_path, FakeJudge())
    llm = json.loads(record_path(audited_path(note)).read_text())["runs"][-1]
    assert not DECOY_TEXTS & {r["text"] for r in llm["removed"]}
    assert "decoys    3/3 noise" in "\n".join(printed)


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
    return {"batches": [(keys, lines)], "results": [(keys, Accepted(tuple(answers)))]}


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
def test_route_agrees_with_apply_and_review(
    verdicts: dict[str, str], decoy: str | None
) -> None:
    """G-c lives in three places. Whatever apply or review would act on, route
    sends the run there. Route can't see decoys, so it may send the run to a
    node that then finds nothing: that's allowed."""
    state = _state(verdicts, decoy)
    nxt = route(state).goto
    assert isinstance(nxt, list)
    if judged(state, "noise"):
        assert "apply" in nxt
    if judged(state, "review"):
        assert "review" in nxt
    if not set(verdicts.values()) & {"noise", "review"}:
        assert nxt == ["report"]


def test_no_noise_skips_apply_and_writes_nothing(note: Path, tmp_path: Path) -> None:
    class KeepAll(FakeJudge):
        async def __call__(self, batch: KeptBatch) -> GateResult:
            keys = [{"spread_number": b.spread, "line_number": b.line} for b in batch]
            return Accepted(tuple(KeepVerdict(**k, verdict="keep") for k in keys))

    _, printed = start(note, tmp_path, KeepAll())
    assert not audited_path(note).exists()
    assert "applied   nothing" in "\n".join(printed)


def test_a_rejected_batch_is_listed_and_skipped(note: Path, tmp_path: Path) -> None:
    class RejectOne(FakeJudge):
        async def __call__(self, batch: KeptBatch) -> GateResult:
            if any(line.text == "NOISE 1 qz" for line in batch):
                return Rejected(RejectionKind.NO_REPLY, "no reply", "")
            return await super().__call__(batch)

    _, printed = start(note, tmp_path, RejectOne())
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

    _, printed = start(note, tmp_path, None, from_run=saved)
    applied = json.loads(run_file_path(note).read_text())
    assert [a["text"] for a in applied["applied"]] == ["NOISE 1 qz"]
    assert applied["report"] == str(saved)
    assert "NOISE 2 qz" in audited_path(note).read_text()  # not in the report
    assert any(p.startswith("replayed:") for p in printed)


def test_resuming_a_finished_run_says_so(note: Path, tmp_path: Path) -> None:
    run_id, _ = start(note, tmp_path, FakeJudge())
    assert resume(tmp_path, run_id, FakeJudge()) == [
        f"run {run_id} has already finished"
    ]
