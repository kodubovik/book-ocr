"""The evaluator's report: every batch with its result, plus a summary.

The summary scores the verdicts three ways:
- **verdicts**: how the model judged the real removed lines;
- **decoys**: real body lines mixed in. "restore" is a catch, "noise" a miss;
- **gold**: removed lines on spreads with hand-made labels
  (`data/gold/spread_NNN.labels.json`). A line labelled `wrongly_removed`
  should come back "restore"; every other removal there is real noise.
Lines in rejected batches have no verdict and are counted as unanswered.
"""

import json
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from ocr_pipeline.llm.client import UsageLog
from ocr_pipeline.llm.models import Accepted, GateResult, KeptVerdict, RemovedVerdict
from ocr_pipeline.llm.request import Batch

# Gold labels: spread -> the removed lines labelled as wrongly removed.
GoldLabels = dict[int, set[str]]


def load_gold_labels(gold_dir: Path | None) -> GoldLabels:
    """`wrongly_removed` per labelled spread. No or missing directory: no labels."""
    if gold_dir is None or not gold_dir.is_dir():
        return {}
    labels: GoldLabels = {}
    for path in sorted(gold_dir.glob("spread_*.labels.json")):
        data = json.loads(path.read_text())
        labels[data["spread"]] = set(data.get("wrongly_removed", []))
    return labels


def _verdicts_by_key(
    result: GateResult,
) -> dict[tuple[int, int], RemovedVerdict | KeptVerdict]:
    if not isinstance(result, Accepted):
        return {}
    return {(v.spread_number, v.line_number): v for v in result.verdicts}


def summarise(
    batches: list[Batch], results: list[GateResult], gold: GoldLabels
) -> dict[str, Any]:
    """Counts for the report and the console."""
    if len(batches) != len(results):
        raise ValueError(f"{len(batches)} batches but {len(results)} results")
    rejected: Counter[str] = Counter()
    verdicts: Counter[str] = Counter()
    decoys: Counter[str] = Counter()
    gold_counts: Counter[str] = Counter()
    for batch, result in zip(batches, results, strict=True):
        if not isinstance(result, Accepted):
            rejected[result.kind] += 1
        answers = _verdicts_by_key(result)
        for line in batch:
            v = answers.get(line.key)
            verdict = v.verdict if v else "unanswered"
            if line.decoy:
                decoys[verdict] += 1
                continue
            verdicts[verdict] += 1
            if line.spread in gold:
                truth = "restore" if line.text in gold[line.spread] else "noise"
                if verdict in ("unanswered", "review"):
                    gold_counts[verdict] += 1
                else:
                    gold_counts["agree" if verdict == truth else "disagree"] += 1
    return {
        "batches": len(batches),
        "accepted": len(batches) - sum(rejected.values()),
        "rejected": dict(rejected),
        "verdicts": dict(verdicts),
        "decoys": dict(decoys),
        "gold": dict(gold_counts),
    }


def _result_record(result: GateResult) -> dict[str, Any]:
    if isinstance(result, Accepted):
        return {
            "status": "accepted",
            "verdicts": [v.model_dump() for v in result.verdicts],
        }
    return {"status": "rejected", **asdict(result)}


def build_report(
    batches: list[Batch],
    results: list[GateResult],
    gold: GoldLabels,
    settings: dict[str, Any],
    usage: UsageLog | None = None,
) -> dict[str, Any]:
    """Everything needed to read the run back later: the settings, each batch
    (decoys marked) with its result, the summary and the tokens used."""
    return assemble_report(
        summarise(batches, results, gold),
        [[line._asdict() for line in batch] for batch in batches],
        results,
        settings,
        usage.total() if usage else {},
        [usage.for_batch(b) if usage else {} for b in batches],
    )


def assemble_report(
    summary: dict[str, Any],
    lines: list[list[dict[str, Any]]],
    results: list[GateResult],
    settings: dict[str, Any],
    usage: dict[str, int],
    batch_usage: list[dict[str, int]],
) -> dict[str, Any]:
    """The report's layout, shared by the removed-line and kept-line runs."""
    return {
        "date": datetime.now().isoformat(timespec="seconds"),
        "settings": settings,
        "summary": summary,
        "usage": usage,
        "batches": [
            {"lines": batch, **_result_record(result), "usage": used}
            for batch, result, used in zip(lines, results, batch_usage, strict=True)
        ],
    }


def format_usage(usage: dict[str, int]) -> str:
    """One console line: the tokens the run used, as the API reported them."""
    if not usage:
        return "tokens    not reported"
    names = ("prompt_tokens", "completion_tokens", "total_tokens")
    shown = [f"{k.removesuffix('_tokens')} {usage[k]:,}" for k in names if k in usage]
    return "tokens    " + ", ".join(shown)


def write_report(report: dict[str, Any], out_dir: Path, name: str) -> Path:
    """Save as `<out_dir>/<timestamp>-<name>.json`; returns the path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe = "".join(c if c.isalnum() or c in "-." else "_" for c in name)
    path = out_dir / f"{stamp}-{safe}.json"
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    return path


def format_summary(summary: dict[str, Any]) -> str:
    """A few lines for the console."""

    def counts(c: dict[str, int]) -> str:
        return ", ".join(f"{k} {n}" for k, n in sorted(c.items())) or "none"

    decoys = summary["decoys"]
    total = sum(decoys.values())
    caught = f"{decoys.get('restore', 0)}/{total}" if total else "no decoys"
    return "\n".join(
        [
            f"batches   {summary['accepted']}/{summary['batches']} accepted;"
            f" rejected: {counts(summary['rejected'])}",
            f"verdicts  {counts(summary['verdicts'])}",
            f"decoys    {caught} restored ({counts(decoys)})",
            f"gold      {counts(summary['gold'])}",
        ]
    )
