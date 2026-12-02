"""The graph's nodes, against the node table in review.md (M3-2 brief, item 3)
and the State type in `state.py`.

select ─► (one Send per batch) evaluate ─► route ─┬─► apply ──┬─► report
                                                  ├─► review ─┤
                                                  └───────────┘
`route` is a node, not a conditional edge (AU-1): the plain edge
`evaluate → route` runs it once, after every batch task. A conditional edge
on `evaluate` would run once per task, with that task's result only.
"""

import json
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.runtime import Runtime
from langgraph.types import Command, Send

from ocr_pipeline.assemble import (
    LineRecord,
    read_lines,
    record_path,
    render,
    write_lines,
)
from ocr_pipeline.graph.state import State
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

Key = tuple[int, int]
BatchId = tuple[Key, ...]
Judge = Callable[[KeptBatch], Awaitable[GateResult]]
Next = Literal["apply", "review", "report"]  # where `route` may send the run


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
    def gold_dir(self) -> Path:
        return Path(self.settings["gold_dir"])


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


def run_file_path(note: Path) -> Path:
    """`out/package.md` -> `out/package.audited.run.json`."""
    return note.with_name(f"{note.stem}.audited.run.json")


# --- G-c: the verdicts, read the same way by route, apply and review ---


def verdict_names(results: list[tuple[list[Key], GateResult]]) -> set[str]:
    """Every verdict in the accepted results, decoys included (`route` reads
    only `results`, so it can't tell them apart)."""
    return {
        v.verdict
        for _, result in results
        if isinstance(result, Accepted)
        for v in result.verdicts
    }


def judged(
    state: State, verdict: Literal["noise", "review"]
) -> list[tuple[SuspectLine, str]]:
    """The real (non-decoy) lines with this verdict, and the model's reason,
    in note order."""
    results = {batch_id(keys): result for keys, result in state["results"]}
    out: list[tuple[SuspectLine, str]] = []
    for keys, batch in state["batches"]:
        result = results.get(batch_id(keys))
        if not isinstance(result, Accepted):
            continue
        answers = {(v.spread_number, v.line_number): v for v in result.verdicts}
        for line in batch:
            v = answers.get(line.key)
            if v is not None and v.verdict == verdict and not line.decoy:
                out.append((line, getattr(v, "reason", "")))
    return sorted(out, key=lambda pair: pair[0].line)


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
    return {"batches": [([line.key for line in b], b) for b in batches]}


def fan_out(state: State) -> list[Send]:
    """One `evaluate` task per batch (G-a); LangGraph runs them in parallel,
    capped by the run's `max_concurrency`."""
    return [
        Send("evaluate", BatchTask(keys=keys, batch=batch))
        for keys, batch in state["batches"]
    ]


async def evaluate(
    task: BatchTask, *, runtime: Runtime[AuditContext]
) -> dict[str, Any]:
    """Judge one batch: the model through the gate, or a replayed answer."""
    result = await runtime.context.judge(task["batch"])
    return {"results": [(task["keys"], result)]}


def route(state: State) -> Command[Next]:
    """G-c: `noise` → apply, `review` → review, both, or straight to report.
    Writes nothing. The `Literal` tells LangGraph (and the drawn graph) where
    the run may go."""
    names = verdict_names(state["results"])
    steps: tuple[tuple[Next, str], ...] = (("apply", "noise"), ("review", "review"))
    nxt = [node for node, verdict in steps if verdict in names]
    return Command(goto=nxt or ["report"])


def apply(state: State, *, runtime: Runtime[AuditContext]) -> dict[str, Any]:
    """G-d: write `<note>.audited.*` with every real `noise` line removed
    (`by="llm"`, `rule=None`). The input files are only read. The output
    paths follow from the note, so only `removed` goes to the State."""
    ctx = runtime.context
    note = state["input_path"]
    removed = judged(state, "noise")
    records = read_lines(note)
    records = mark_llm_removed(records, [line for line, _ in removed])
    output = audited_path(note)
    write_audited(note, output, records, removed)
    audit = run_file_path(note)
    report = ctx.report_path or ctx.source_report
    run = {
        "run_id": ctx.run_id,
        "date": datetime.now().isoformat(timespec="seconds"),
        "settings": ctx.settings,
        "report": str(report) if report else None,
        "applied": [
            {"spread": line.spread, "line": line.line, "text": line.text, "reason": r}
            for line, r in removed
        ],
    }
    audit.write_text(json.dumps(run, indent=1, ensure_ascii=False) + "\n")
    return {"removed": removed}


def mark_llm_removed(
    records: list[LineRecord], lines: list[SuspectLine]
) -> list[LineRecord]:
    """Mark these kept lines as filtered by the LLM. A line that isn't kept
    with the same text means the batches don't belong to this note."""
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
            r = {**r, "status": "filtered", "by": "llm", "rule": None}
        out.append(r)
    if by_line:
        raise ValueError(f"lines not in the note: {sorted(by_line)}")
    return out


def write_audited(
    note: Path,
    output: Path,
    records: list[LineRecord],
    removed: list[tuple[SuspectLine, str]],
) -> None:
    """The audited note, its `.lines.json`, and its `.removed.json`: the
    input's runs plus one `audit` run with the LLM's removals."""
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
                    "by": "llm",
                    "rule": None,
                    "score": line.score,
                }
                for line, _ in removed
            ],
        }
    )
    record = {"note": output.name, "runs": runs}
    text = json.dumps(record, indent=2, ensure_ascii=False) + "\n"
    record_path(output).write_text(text)


def review(state: State) -> dict[str, Any]:
    """List the real lines judged `review`; M3-3 puts a person here."""
    return {"reviewed": judged(state, "review")}


def report(state: State, *, runtime: Runtime[AuditContext]) -> dict[str, Any]:
    """Print M3-1's summary, what was applied and what waits for review; write
    the full LLM report (not with --from-run, whose report already exists)."""
    ctx = runtime.context
    records = read_lines(state["input_path"])
    batches = [batch for _, batch in state["batches"]]
    by_id = {batch_id(keys): result for keys, result in state["results"]}
    results = [by_id[batch_id(keys)] for keys, _ in state["batches"]]
    gold = load_gold(ctx.gold_dir)
    summary = summarise_kept(batches, results, records, gold)
    ctx.out(format_kept_summary(summary))
    removed = state.get("removed", [])
    reviewed = state.get("reviewed", [])
    if "removed" in state:
        output = audited_path(state["input_path"])
        ctx.out(f"applied   {len(removed)} lines → {output}")
    else:
        ctx.out("applied   nothing: no `noise` verdict, no audited files written")
    ctx.out(f"review    {len(reviewed)} lines, listed only (M3-3 adds the person)")
    for line, reason in reviewed:
        ctx.out(f"            - s{line.spread} l{line.line} {line.text!r}: {reason}")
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
