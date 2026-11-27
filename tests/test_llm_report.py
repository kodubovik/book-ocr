"""The evaluator's report and its summary."""

import json
from pathlib import Path

from ocr_pipeline.llm.models import (
    Accepted,
    GateResult,
    NoiseVerdict,
    Rejected,
    RejectionKind,
    RestoreVerdict,
    ReviewVerdict,
)
from ocr_pipeline.llm.report import (
    build_report,
    format_summary,
    load_gold_labels,
    summarise,
    write_report,
)
from ocr_pipeline.llm.request import LineToJudge

GOOD = "The cell membrane keeps its own boundary."
BATCH_1 = [
    LineToJudge(16, 3, "a"),  # gold spread: real noise
    LineToJudge(16, 4, "Real words"),  # gold spread: labelled wrongly removed
    LineToJudge(30, 1, "137"),  # no gold
    LineToJudge(30, 9, GOOD, decoy=True),
]
BATCH_2 = [LineToJudge(31, 2, "xiv"), LineToJudge(31, 8, GOOD, decoy=True)]
GOLD = {16: {"Real words"}}

RESULTS: list[GateResult] = [
    Accepted(
        (
            NoiseVerdict(spread_number=16, line_number=3, verdict="noise"),
            NoiseVerdict(spread_number=16, line_number=4, verdict="noise"),
            ReviewVerdict(
                spread_number=30, line_number=1, verdict="review", reason="?"
            ),
            RestoreVerdict(
                spread_number=30, line_number=9, verdict="restore", reason="prose"
            ),
        )
    ),
    Rejected(RejectionKind.NO_REPLY, "no reply (3 attempts, last: ConnectError)", ""),
]


def test_summary_counts_verdicts_decoys_and_gold() -> None:
    assert summarise([BATCH_1, BATCH_2], RESULTS, GOLD) == {
        "batches": 2,
        "accepted": 1,
        "rejected": {"no_reply": 1},
        "verdicts": {"noise": 2, "review": 1, "unanswered": 1},
        "decoys": {"restore": 1, "unanswered": 1},
        "gold": {"agree": 1, "disagree": 1},
    }


def test_report_keeps_each_batch_with_its_result(tmp_path: Path) -> None:
    report = build_report([BATCH_1, BATCH_2], RESULTS, GOLD, {"provider": "local"})
    path = write_report(report, tmp_path, "local-qwen3:14b")
    assert path.name.endswith("-local-qwen3_14b.json")
    saved = json.loads(path.read_text())
    first, second = saved["batches"]
    assert first["status"] == "accepted"
    assert first["lines"][3] == {"spread": 30, "line": 9, "text": GOOD, "decoy": True}
    assert first["verdicts"][2]["verdict"] == "review"
    assert second == {
        "lines": [
            {"spread": 31, "line": 2, "text": "xiv", "decoy": False},
            {"spread": 31, "line": 8, "text": GOOD, "decoy": True},
        ],
        "status": "rejected",
        "kind": "no_reply",
        "message": "no reply (3 attempts, last: ConnectError)",
        "raw": "",
        "usage": {},
    }
    assert saved["usage"] == {}


def test_gold_labels_come_from_the_labels_files(tmp_path: Path) -> None:
    (tmp_path / "spread_016.labels.json").write_text(
        json.dumps({"spread": 16, "missed_noise": [], "wrongly_removed": ["x y"]})
    )
    (tmp_path / "spread_016.md").write_text("gold text")
    assert load_gold_labels(tmp_path) == {16: {"x y"}}
    assert load_gold_labels(tmp_path / "missing") == {}


def test_console_summary() -> None:
    text = format_summary(summarise([BATCH_1, BATCH_2], RESULTS, GOLD))
    assert "batches   1/2 accepted; rejected: no_reply 1" in text
    assert "decoys    1/2 restored" in text
