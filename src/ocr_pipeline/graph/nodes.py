"""The graph's nodes, against the State type in `state.py`: each node reads
the State and returns only the keys it changes.

select ─► (one Send per batch) evaluate ─► route ─┬─► review ─┬─► apply ─► report
                                                  │           └──────────►│
                                                  └──────────────────────►│
`route` is a node, not a conditional edge (AU-1): the plain edge
`evaluate → route` runs it once, after every batch task. A conditional edge
on `evaluate` would run once per task, with that task's result only.
`review` asks a person about each line (`interrupt`, H-d) and goes on to
`apply` only when some answer is `remove`; `report` writes the run file.
"""

import json
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, TypedDict, get_args

from langgraph.runtime import Runtime
from langgraph.types import Command, Send, interrupt

from ocr_pipeline.assemble import (
    LineRecord,
    lines_path,
    read_lines,
    record_path,
    render,
    write_lines,
)
from ocr_pipeline.graph.state import Key, ReviewAnswer, State
from ocr_pipeline.llm.client import UsageLog
from ocr_pipeline.llm.kept import (
    KeptBatch,
    build_kept_batches,
    build_kept_report,
    format_kept_summary,
    load_gold,
    select_suspects,
    summarise_kept,
)
from ocr_pipeline.llm.models import Accepted, GateResult, Rejected
from ocr_pipeline.llm.report import format_usage
from ocr_pipeline.llm.suspect import SuspectLine

BatchId = tuple[Key, ...]
Judge = Callable[[KeptBatch], Awaitable[GateResult]]
AfterRoute = Literal["review", "report"]  # where `route` may send the run
AfterReview = Literal["apply", "report"]  # where `review` may send it
ASKED = ("noise", "review")  # the model's verdicts a person decides (H-a)


@dataclass
class AuditContext:
    """What the nodes need besides the State: fixed for the run, never
    checkpointed. `--resume` builds it again from the run's saved settings,
    which are the one source for the values below (AU-5)."""

    judge: Judge
    run_id: str
    settings: dict[str, Any]  # run.run_settings(); saved in audit_runs
    saved_batches: list[KeptBatch] | None = None  # --from-run
    report_path: Path | None = None  # report writes the full LLM report here
    source_report: Path | None = None  # --from-run: the replayed report
    usage: UsageLog | None = None
    out: Callable[[str], None] = print

    @property
    def batch_size(self) -> int:
        return int(self.settings["batch_size"])

    @property
    def decoys_per_batch(self) -> int:
        return int(self.settings["decoys_per_batch"])

    @property
    def seed(self) -> int:
        return int(self.settings["seed"])

    @property
    def limit(self) -> int | None:
        limit = self.settings["limit"]
        return None if limit is None else int(limit)

    @property
    def gold_dir(self) -> Path | None:
        gold = self.settings["gold_dir"]
        return None if gold is None else Path(gold)


class BatchTask(TypedDict):
    """One `Send`'s input: a batch and its id. Not part of the State."""

    keys: list[Key]
    batch: KeptBatch


def batch_id(keys: Iterable[Iterable[int]]) -> BatchId:
    """A batch's id: its line keys. The checkpoint gives tuples back as lists
    (ST-4), so ids are always rebuilt through here before comparing."""
    return tuple((int(s), int(n)) for s, n in keys)


def audited_path(note: Path) -> Path:
    """`out/package.md` -> `out/package.audited.md` (decision 38)."""
    return note.with_name(f"{note.stem}.audited{note.suffix}")


class Question(TypedDict):
    """What the person sees for one line (H-b): the `interrupt` payload."""

    number: int  # 1-based, of `total`
    total: int
    spread: int
    line: int
    text: str
    before: list[str]
    after: list[str]
    verdict: str  # the model's
    reason: str


def run_file_path(note: Path) -> Path:
    """`out/package.md` -> `out/package.audited.run.json`."""
    return note.with_name(f"{note.stem}.audited.run.json")


def line_keys(batch: KeptBatch) -> list[Key]:
    """A batch's id as stored with its result (AU-6: computed, not stored)."""
    return [line.key for line in batch]


# --- the verdicts, read the same way by route, review and report ---


def verdict_names(results: list[tuple[list[Key], GateResult]]) -> set[str]:
    """Every verdict in the accepted results, decoys included (`route` reads
    only `results`, so it can't tell them apart)."""
    return {
        v.verdict
        for _, result in results
        if isinstance(result, Accepted)
        for v in result.verdicts
    }


def verdicts_by_key(
    results: list[tuple[list[Key], GateResult]],
) -> dict[Key, tuple[str, str]]:
    """The model's verdict and reason per line, from the accepted results."""
    return {
        (v.spread_number, v.line_number): (v.verdict, getattr(v, "reason", ""))
        for _, result in results
        if isinstance(result, Accepted)
        for v in result.verdicts
    }


def to_ask(state: State) -> list[tuple[SuspectLine, str, str]]:
    """The real (non-decoy) lines the model judged `noise` or `review`, with
    the verdict and the reason, in note order. Built from the State only, so
    it comes out the same each time `review` re-runs on resume."""
    verdicts = verdicts_by_key(state["results"])
    out = []
    for batch in state["batches"]:
        for line in batch:
            found = verdicts.get(line.key)
            if found is not None and found[0] in ASKED and not line.decoy:
                out.append((line, *found))
    return sorted(out, key=lambda row: row[0].line)


def question(
    line: SuspectLine, verdict: str, reason: str, n: int, total: int
) -> Question:
    return Question(
        number=n,
        total=total,
        spread=line.spread,
        line=line.line,
        text=line.text,
        before=list(line.before),
        after=list(line.after),
        verdict=verdict,
        reason=reason,
    )


# --- nodes ---


def select(state: State, *, runtime: Runtime[AuditContext]) -> dict[str, Any]:
    """M3-1's selection and batching, or the batches of a replayed report."""
    ctx = runtime.context
    if ctx.saved_batches is not None:
        batches = ctx.saved_batches
    else:
        records = read_lines(state["input_path"])
        batches = build_kept_batches(
            select_suspects(records),
            records,
            batch_size=ctx.batch_size,
            decoys_per_batch=ctx.decoys_per_batch,
            seed=ctx.seed,
        )[: ctx.limit]
    return {"batches": batches}


def fan_out(state: State) -> list[Send]:
    """One `evaluate` task per batch (G-a); LangGraph runs them in parallel,
    capped by the run's `max_concurrency`."""
    return [
        Send("evaluate", BatchTask(keys=line_keys(batch), batch=batch))
        for batch in state["batches"]
    ]


async def evaluate(
    task: BatchTask, *, runtime: Runtime[AuditContext]
) -> dict[str, Any]:
    """Judge one batch: the model through the gate, or a replayed answer."""
    result = await runtime.context.judge(task["batch"])
    return {"results": [(task["keys"], result)]}


def route(state: State) -> Command[AfterRoute]:
    """Any `noise` or `review` verdict → `review` (a person decides, H-a);
    otherwise straight to `report`. Writes nothing. The `Literal` tells
    LangGraph (and the drawn graph) where the run may go. Route can't see
    decoys, so `review` may find nothing to ask."""
    names = verdict_names(state["results"])
    return Command(goto="review" if names & set(ASKED) else "report")


def review(state: State) -> Command[AfterReview]:
    """Ask the person about each line, one `interrupt` per line (H-d). On
    resume the node runs again from here: answered questions return their
    saved answer, the first unanswered one is asked. Nothing before the
    questions writes a file or calls a model."""
    rows = to_ask(state)
    reviewed: list[tuple[SuspectLine, ReviewAnswer]] = []
    for n, (line, verdict, reason) in enumerate(rows, 1):
        answer = interrupt(question(line, verdict, reason, n, len(rows)))
        if answer not in get_args(ReviewAnswer):
            raise ValueError(
                f"not an answer: {answer!r} (one of {get_args(ReviewAnswer)})"
            )
        reviewed.append((line, answer))
    goto: AfterReview = "apply" if any(a == "remove" for _, a in reviewed) else "report"
    return Command(update={"reviewed": reviewed}, goto=goto)


def apply(state: State) -> dict[str, Any]:
    """Write `<note>.audited.*` with the lines answered `remove` removed
    (`by="human"`, `rule=None`, H-f). Runs only when there is one. The input
    files are only read; the output paths follow from the note."""
    note = state["input_path"]
    removed = [line for line, answer in state["reviewed"] if answer == "remove"]
    records = mark_removed(read_lines(note), removed, by="human")
    write_audited(note, audited_path(note), records, removed, by="human")
    return {"removed": removed}


def mark_removed(
    records: list[LineRecord], lines: list[SuspectLine], *, by: str
) -> list[LineRecord]:
    """Mark these kept lines as filtered `by` whoever decided. A line that
    isn't kept with the same text means the batches don't belong to this
    note."""
    by_line = {line.line: line for line in lines}
    out: list[LineRecord] = []
    for r in records:
        line = by_line.pop(r["line"], None)
        if line is not None:
            if r["status"] != "kept" or r["text"] != line.text:
                raise ValueError(
                    f"line {r['line']} ({line.text!r}) is not a kept line of the"
                    " note: the batches don't match its .lines.json"
                )
            r = {**r, "status": "filtered", "by": by, "rule": None}
        out.append(r)
    if by_line:
        raise ValueError(f"lines not in the note: {sorted(by_line)}")
    return out


def write_audited(
    note: Path,
    output: Path,
    records: list[LineRecord],
    removed: list[SuspectLine],
    *,
    by: str,
) -> None:
    """The audited note, its `.lines.json`, and its `.removed.json`: the
    input's runs plus one `audit` run with its removals."""
    output.write_text(render(records))
    write_lines(output, records)
    source = record_path(note)
    runs = json.loads(source.read_text())["runs"] if source.exists() else []
    runs.append(
        {
            "command": "audit",
            "date": datetime.now().isoformat(timespec="seconds"),
            "removed": [
                {
                    "spread": line.spread,
                    "line": line.line,
                    "text": line.text,
                    "by": by,
                    "rule": None,
                    "score": line.score,
                }
                for line in removed
            ],
        }
    )
    record = {"note": output.name, "runs": runs}
    text = json.dumps(record, indent=2, ensure_ascii=False) + "\n"
    record_path(output).write_text(text)


def report(state: State, *, runtime: Runtime[AuditContext]) -> dict[str, Any]:
    """Print M3-1's summary and the person's answers; write the run file on
    every run (answers, the model's reasons, the `fix` list) and the full LLM
    report (not with --from-run, whose report already exists)."""
    ctx = runtime.context
    note = state["input_path"]
    records = read_lines(note)
    batches = state["batches"]
    by_id = {batch_id(keys): result for keys, result in state["results"]}
    results = [by_id[batch_id(line_keys(b))] for b in batches]
    gold = load_gold(ctx.gold_dir)
    summary = summarise_kept(batches, results, records, gold)
    ctx.out(format_kept_summary(summary))
    reviewed = state.get("reviewed", [])
    removed = state.get("removed", [])
    counts = {a: sum(1 for _, x in reviewed if x == a) for a in get_args(ReviewAnswer)}
    ctx.out(
        f"answered  {len(reviewed)} lines: "
        + " · ".join(f"{a} {n}" for a, n in counts.items())
    )
    if "removed" in state:
        ctx.out(f"removed   {len(removed)} lines → {audited_path(note)}")
    else:
        ctx.out(
            "removed   nothing: no line answered `remove`, no audited files written"
        )
        stale = drop_stale_audited(note)
        if stale:
            ctx.out(f"          deleted {len(stale)} audited files of an earlier run")
    for line, answer in reviewed:
        if answer == "fix":
            ctx.out(f"  fix     s{line.spread} l{line.line} {line.text!r}")
    write_run_file(note, ctx, state["results"], reviewed)
    ctx.out(f"run file: {run_file_path(note)}")
    for keys, result in state["results"]:
        if isinstance(result, Rejected):
            s, n = batch_id(keys)[0]
            ctx.out(f"skipped   batch from s{s} l{n}: {result.kind}: {result.message}")
    if ctx.usage is not None:
        ctx.out(format_usage(ctx.usage.total()))
    if ctx.report_path is not None:
        full = build_kept_report(
            batches, results, records, gold, ctx.settings, ctx.usage
        )
        ctx.report_path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(full, indent=1, ensure_ascii=False) + "\n"
        ctx.report_path.write_text(text)
        ctx.out(f"report: {ctx.report_path}")
    elif ctx.source_report is not None:
        ctx.out(f"replayed: {ctx.source_report}")
    return {}


def write_run_file(
    note: Path,
    ctx: AuditContext,
    results: list[tuple[list[Key], GateResult]],
    reviewed: list[tuple[SuspectLine, ReviewAnswer]],
) -> None:
    """`<note>.audited.run.json`: each answer next to the model's verdict and
    reason (H-f), and the `fix` lines on their own for a later fix step."""
    verdicts = verdicts_by_key(results)

    def entry(line: SuspectLine, answer: ReviewAnswer) -> dict[str, Any]:
        verdict, reason = verdicts.get(line.key, ("", ""))
        return {
            "spread": line.spread,
            "line": line.line,
            "text": line.text,
            "verdict": verdict,
            "reason": reason,
            "answer": answer,
        }

    answers = [entry(line, answer) for line, answer in reviewed]
    report = ctx.report_path or ctx.source_report
    run = {
        "run_id": ctx.run_id,
        "date": datetime.now().isoformat(timespec="seconds"),
        "settings": ctx.settings,
        "report": str(report) if report else None,
        "answers": answers,
        "fix": [a for a in answers if a["answer"] == "fix"],
    }
    text = json.dumps(run, indent=1, ensure_ascii=False) + "\n"
    run_file_path(note).write_text(text)


def drop_stale_audited(note: Path) -> list[Path]:
    """Delete `<note>.audited.{md,lines.json,removed.json}` left by an earlier
    run, so they can't sit next to this run's run file (AU-7). Called only
    when `apply` didn't run. The input files are never touched."""
    output = audited_path(note)
    stale = [p for p in (output, lines_path(output), record_path(output)) if p.exists()]
    for p in stale:
        p.unlink()
    return stale
