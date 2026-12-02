"""Wire the nodes into the M3-2 graph, and open the SQLite checkpointer."""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import aiosqlite
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from ocr_pipeline.graph import nodes
from ocr_pipeline.graph.nodes import AuditContext
from ocr_pipeline.graph.state import State

# Our types in the State, allowed back out of the checkpoint (ST-4). Without
# this list LangGraph warns, and a future version refuses to load them.
CHECKPOINT_TYPES = [
    ("ocr_pipeline.llm.suspect", "SuspectLine"),
    ("ocr_pipeline.llm.models", "Accepted"),
    ("ocr_pipeline.llm.models", "Rejected"),
    ("ocr_pipeline.llm.models", "RejectionKind"),
    ("ocr_pipeline.llm.models", "KeptNoiseVerdict"),
    ("ocr_pipeline.llm.models", "KeepVerdict"),
    ("ocr_pipeline.llm.models", "ReviewVerdict"),
]


def build_graph() -> StateGraph[State, AuditContext, State, State]:
    g = StateGraph(State, context_schema=AuditContext)
    g.add_node("select", nodes.select)
    # its input is one Send's BatchTask, not the State; LangGraph's overloads
    # don't accept a TypedDict input other than the State's under mypy
    g.add_node("evaluate", nodes.evaluate, input_schema=nodes.BatchTask)  # type: ignore[call-overload]
    g.add_node("route", nodes.route)  # returns Command(goto=...): no edges out
    g.add_node("apply", nodes.apply)
    g.add_node("review", nodes.review)
    g.add_node("report", nodes.report)
    g.add_edge(START, "select")
    g.add_conditional_edges("select", nodes.fan_out, ["evaluate"])
    g.add_edge("evaluate", "route")  # once, after every batch task
    g.add_edge("apply", "report")
    g.add_edge("review", "report")
    g.add_edge("report", END)
    return g


def compile_graph(
    checkpointer: AsyncSqliteSaver,
) -> CompiledStateGraph[State, AuditContext, State, State]:
    return build_graph().compile(checkpointer=checkpointer)


@asynccontextmanager
async def open_checkpoints(path: Path) -> AsyncIterator[AsyncSqliteSaver]:
    """The SQLite checkpointer at `path`, plus the `audit_runs` table that
    keeps each run's settings for `--resume`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(path) as conn:
        await conn.execute(
            "CREATE TABLE IF NOT EXISTS audit_runs"
            " (run_id TEXT PRIMARY KEY, settings TEXT NOT NULL)"
        )
        await conn.commit()
        serde = JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES)
        yield AsyncSqliteSaver(conn, serde=serde)


async def save_settings(
    saver: AsyncSqliteSaver, run_id: str, settings: dict[str, Any]
) -> None:
    await saver.conn.execute(
        "INSERT INTO audit_runs VALUES (?, ?)", (run_id, json.dumps(settings))
    )
    await saver.conn.commit()


async def load_settings(saver: AsyncSqliteSaver, run_id: str) -> dict[str, Any]:
    async with saver.conn.execute(
        "SELECT settings FROM audit_runs WHERE run_id = ?", (run_id,)
    ) as cur:
        row = await cur.fetchone()
    if row is None:
        raise KeyError(f"no audit run {run_id!r}")
    settings: dict[str, Any] = json.loads(row[0])
    return settings
