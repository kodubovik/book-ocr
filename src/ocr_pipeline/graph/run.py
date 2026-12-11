"""Start or resume one `audit` run: settings, the judge (a model or a saved
report), the context, and the graph call."""

import asyncio
import json
import secrets
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, cast, get_args

import httpx
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from pydantic import TypeAdapter

from ocr_pipeline.graph.build import (
    compile_graph,
    load_settings,
    open_checkpoints,
    save_settings,
)
from ocr_pipeline.graph.nodes import AuditContext, Judge, Question, batch_id
from ocr_pipeline.graph.state import ReviewAnswer, State
from ocr_pipeline.llm.client import UsageLog, api_key, make_call, providers
from ocr_pipeline.llm.evaluator import evaluate_batch
from ocr_pipeline.llm.kept import KeptBatch, build_kept_messages
from ocr_pipeline.llm.models import (
    Accepted,
    GateResult,
    KeptAnswer,
    KeptVerdict,
    Rejected,
    RejectionKind,
)
from ocr_pipeline.llm.suspect import SuspectLine

_VERDICT = TypeAdapter[KeptVerdict](KeptVerdict)

# Answers one question; None means "stop here" (resume later with --resume)
Ask = Callable[[Question], ReviewAnswer | None]
# what may be typed: the whole word or its first letter
TYPED: dict[str, ReviewAnswer] = {
    k: a for a in get_args(ReviewAnswer) for k in (a, a[0])
}


def new_run_id() -> str:
    """`20261130-153012-a1b2c3`: sortable, and unique enough for one user."""
    return f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


def suspect_from_dict(d: dict[str, Any]) -> SuspectLine:
    """A `SuspectLine` from a saved report's `asdict` form."""
    return SuspectLine(
        d["spread"],
        d["line"],
        d["text"],
        tuple(d["before"]),
        tuple(d["after"]),
        d["score"],
        d.get("decoy", False),
    )


def result_from_dict(d: dict[str, Any]) -> GateResult:
    """A gate result from a saved report's batch record."""
    if d["status"] == "accepted":
        return Accepted(tuple(_VERDICT.validate_python(v) for v in d["verdicts"]))
    return Rejected(RejectionKind(d["kind"]), d["message"], d["raw"])


def load_saved_run(path: Path) -> tuple[list[KeptBatch], dict[Any, GateResult]]:
    """The batches of an `llm-eval --kept` report, and its result per batch."""
    report = json.loads(path.read_text())
    if not report["settings"].get("kept"):
        raise ValueError(f"{path.name} is not a kept-line report (llm-eval --kept)")
    batches: list[KeptBatch] = []
    results: dict[Any, GateResult] = {}
    for b in report["batches"]:
        batch = [suspect_from_dict(d) for d in b["lines"]]
        batches.append(batch)
        results[batch_id(line.key for line in batch)] = result_from_dict(b)
    return batches, results


def replay_judge(results: dict[Any, GateResult]) -> Judge:
    """A judge that answers from a saved run: no call is made."""

    async def judge(batch: KeptBatch) -> GateResult:
        return results[batch_id(line.key for line in batch)]

    return judge


@asynccontextmanager
async def model_judge(
    settings: dict[str, Any], usage: UsageLog
) -> AsyncIterator[Judge]:
    """A judge that sends the batch to the provider, through the gate, with
    the evaluator's retries. Raises KeyError when the API key is missing."""
    provider = providers()[settings["provider"]]
    key = api_key(provider)
    sem = asyncio.Semaphore(settings["concurrency"])
    # no httpx timeout: the evaluator's asyncio.timeout is the one that counts
    async with httpx.AsyncClient(timeout=None) as client:
        call = make_call(
            client,
            provider.url,
            settings["model"],
            key,
            messages=build_kept_messages,
            usage=usage,
        )

        async def judge(batch: KeptBatch) -> GateResult:
            return await evaluate_batch(
                batch,
                call,
                sem,
                timeout_s=settings["timeout_s"],
                answer=KeptAnswer,
            )

        yield judge


def run_settings(
    note: Path,
    *,
    provider: str | None,
    model: str | None,
    concurrency: int | None,
    timeout_s: float | None,
    batch_size: int,
    decoys_per_batch: int,
    seed: int,
    limit: int | None,
    gold_dir: Path | None,
    out_dir: Path,
    from_run: Path | None,
) -> dict[str, Any]:
    """Everything a run needs to be started again with `--resume`, as JSON."""
    if from_run is not None:
        saved = json.loads(from_run.read_text())["settings"]
        provider, model = saved["provider"], saved["model"]
    elif provider is not None:
        p = providers()[provider]
        model = model or p.model
        concurrency = concurrency or p.concurrency
        timeout_s = timeout_s or p.timeout_s
    return {
        "note": str(note),
        "provider": provider,
        "model": model,
        "concurrency": concurrency or 5,
        "timeout_s": timeout_s,
        "batch_size": batch_size,
        "decoys_per_batch": decoys_per_batch,
        "seed": seed,
        "limit": limit,
        "gold_dir": str(gold_dir) if gold_dir else None,
        "out_dir": str(out_dir),
        "from_run": str(from_run) if from_run else None,
    }


def format_question(q: Question) -> str:
    """The line with 2 lines of context, its place, and the model's verdict.
    No score: the person judges the text."""
    rows = [f"[{q['number']}/{q['total']}] spread {q['spread']}, line {q['line']}"]
    rows += [f"      {t}" for t in q["before"]]
    rows.append(f"  >>  {q['text']}")
    rows += [f"      {t}" for t in q["after"]]
    rows.append(f"  model: {q['verdict']}: {q['reason']}")
    return "\n".join(rows)


def terminal_ask(
    read: Callable[[str], str] = input, out: Callable[[str], None] = print
) -> Ask:
    """Ask in the terminal: r(emove) / k(eep) / f(ix); q, Ctrl-C or Ctrl-D
    stops. Anything else is asked again, so only a `ReviewAnswer` reaches the
    graph (a `Literal` isn't checked at run time)."""

    def ask(q: Question) -> ReviewAnswer | None:
        out("")
        out(format_question(q))
        while True:
            try:
                typed = read("  remove / keep / fix (r/k/f), q to stop: ")
            except (EOFError, KeyboardInterrupt):
                out("")
                return None
            word = typed.strip().lower()
            if word in ("q", "quit"):
                return None
            answer = TYPED.get(word)
            if answer is not None:
                return answer
            out(f"  not an answer: {typed!r}")

    return ask


async def audit(
    checkpoints: Path,
    *,
    settings: dict[str, Any] | None = None,
    resume: str | None = None,
    judge: Judge | None = None,
    ask: Ask | None = None,
    out: Callable[[str], None] = print,
) -> str:
    """Start a run with `settings`, or continue run `resume`. Returns the run
    id. `judge` replaces the model and `ask` the terminal (tests). A run that
    stops at a question waits in the checkpoint for `--resume`."""
    ask = ask or terminal_ask(out=out)
    async with open_checkpoints(checkpoints) as saver:
        if resume is not None:
            run_id = resume
            settings = await load_settings(saver, run_id)
        else:
            assert settings is not None
            run_id = new_run_id()
            await save_settings(saver, run_id, settings)
        app = compile_graph(saver)
        config: RunnableConfig = {
            "configurable": {"thread_id": run_id},
            "max_concurrency": settings["concurrency"],
        }
        if resume is not None and not (await app.aget_state(config)).next:
            out(f"run {run_id} has already finished")
            return run_id
        usage = UsageLog()
        saved_batches = None
        source = Path(settings["from_run"]) if settings["from_run"] else None
        async with _judge(settings, judge, usage) as (judge_fn, replay):
            if replay is not None:
                saved_batches, judge_fn = replay
            ctx = AuditContext(
                judge=judge_fn,
                run_id=run_id,
                settings=settings,
                saved_batches=saved_batches,
                report_path=None
                if source
                else Path(settings["out_dir"])
                / f"{run_id}-audit-{settings['provider']}-{settings['model']}.json",
                source_report=source,
                usage=None if source or judge else usage,
                out=out,
            )
            out(f"audit run {run_id}" + (" (resumed)" if resume else ""))
            pending = []
            if resume is None:
                # the State's other keys are written by the nodes
                start = cast(State, {"input_path": Path(settings["note"])})
                result = await app.ainvoke(start, config, context=ctx)
                pending = result.get("__interrupt__", [])
            else:
                # Waiting at a question: ask it again. Invoking with None
                # there would answer it with the last answer given (checked
                # 2026-12-07), so only a run stopped elsewhere is re-invoked.
                pending = list((await app.aget_state(config)).interrupts)
                if not pending:
                    result = await app.ainvoke(None, config, context=ctx)
                    pending = result.get("__interrupt__", [])
            while pending:
                answer = ask(pending[0].value)
                if answer is None:
                    out(f"stopped; continue with: ocr-pipeline audit --resume {run_id}")
                    return run_id
                result = await app.ainvoke(Command(resume=answer), config, context=ctx)
                pending = result.get("__interrupt__", [])
    return run_id


@asynccontextmanager
async def _judge(
    settings: dict[str, Any], judge: Judge | None, usage: UsageLog
) -> AsyncIterator[tuple[Judge, tuple[list[KeptBatch], Judge] | None]]:
    """The judge for this run, plus the saved batches when replaying."""
    if settings["from_run"]:
        batches, results = load_saved_run(Path(settings["from_run"]))
        fn = judge or replay_judge(results)
        yield fn, (batches, fn)
    elif judge is not None:
        yield judge, None
    else:
        async with model_judge(settings, usage) as fn:
            yield fn, None
