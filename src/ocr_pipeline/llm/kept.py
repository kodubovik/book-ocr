"""Kept-line triage (M3-1): the lines the filter kept but that look like
noise, judged by the model in batches with known noise hidden among them.

The input is `<note>.lines.json` (README decision 36). Decisions K-a…K-j in
review.md: select kept OCR lines with score < 40 or letter share < 0.6;
show 2 note lines of context on each side; decoys are lines the noise filter
removed, each under its own permanent line number, shown at a random place in
its own spread. The model never sees a score or the decoy flag.
"""

import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ocr_pipeline.assemble import LineRecord
from ocr_pipeline.evaluate import rules_noise, with_rules_noise
from ocr_pipeline.llm.client import UsageLog
from ocr_pipeline.llm.models import (
    Accepted,
    GateResult,
    KeptAnswer,
    KeptVerdict,
    RemovedVerdict,
)
from ocr_pipeline.llm.report import assemble_report
from ocr_pipeline.llm.suspect import SuspectLine

SCORE_BELOW = 40.0
LETTER_SHARE_BELOW = 0.6
CONTEXT = 2
# Decoys come only from filter rules with no known hit on real text (KT-1):
# rule 4 (`head_with_page_marker`) removed real table-of-contents entries such
# as `GLOSSARY 138` (NF-8), so a removed line isn't always noise.
DECOY_RULES = frozenset({"symbols", "short_fragment", "roman_page_number"})

KeptBatch = list[SuspectLine]


def letter_share(text: str) -> float:
    """Letters among the non-space characters: `"4, ; 4 . — |"` → 0.0."""
    chars = [c for c in text if not c.isspace()]
    return sum(c.isalpha() for c in chars) / len(chars) if chars else 0.0


def is_suspect(record: LineRecord) -> bool:
    """A kept OCR line with a low score or few letters (K-b). A line with no
    score has only punctuation, so its letter share is 0: always selected."""
    if record["status"] != "kept" or not record["ocr"] or not record["text"].strip():
        return False
    score = record["score"]
    low_score = score is not None and score < SCORE_BELOW
    return low_score or letter_share(record["text"]) < LETTER_SHARE_BELOW


def _context(kept: list[LineRecord], at: int) -> tuple[tuple[str, ...], ...]:
    """The note lines around position `at` of the kept lines: up to CONTEXT
    before it, and up to CONTEXT from `at + 1` on."""
    before = tuple(r["text"] for r in kept[max(0, at - CONTEXT) : at])
    after = tuple(r["text"] for r in kept[at + 1 : at + 1 + CONTEXT])
    return before, after


def select_suspects(records: list[LineRecord]) -> list[SuspectLine]:
    """Every suspect line in note order, with its context: the note's lines,
    blank lines and headings included (K-d)."""
    kept = [r for r in records if r["status"] == "kept"]
    out = []
    for at, r in enumerate(kept):
        if is_suspect(r):
            before, after = _context(kept, at)
            spread = r["spread"]
            assert spread is not None  # an OCR line is always inside a spread
            out.append(
                SuspectLine(
                    spread, r["line"], r["text"], before, after, score=r["score"]
                )
            )
    return out


def decoy_pool(records: list[LineRecord], rng: random.Random) -> list[SuspectLine]:
    """Lines the noise filter removed by a rule in DECOY_RULES, as decoys
    (K-e, KT-1): under their own permanent number (K-j), with the context of a
    random place among the kept lines of their own spread (K-h). Spreads with
    no kept line give none."""
    kept = [r for r in records if r["status"] == "kept"]
    places: dict[int, list[int]] = {}
    for at, r in enumerate(kept):
        if r["spread"] is not None:
            places.setdefault(r["spread"], []).append(at)
    out = []
    for r in records:
        spread = r["spread"]
        if (
            r["by"] != "noise_filter"
            or r["rule"] not in DECOY_RULES
            or not r["ocr"]
            or spread is None
            or spread not in places
        ):
            continue
        at = rng.choice(places[spread])
        before = tuple(x["text"] for x in kept[max(0, at - CONTEXT) : at])
        after = tuple(x["text"] for x in kept[at : at + CONTEXT])
        out.append(
            SuspectLine(spread, r["line"], r["text"], before, after, r["score"], True)
        )
    return out


def build_kept_batches(
    suspects: list[SuspectLine],
    records: list[LineRecord],
    *,
    batch_size: int,
    decoys_per_batch: int,
    seed: int,
) -> list[KeptBatch]:
    """Cut the suspects into batches of `batch_size`, in note order, then put
    `decoys_per_batch` decoys into each at random places. The same seed gives
    the same batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    rng = random.Random(seed)
    chunks = [suspects[i : i + batch_size] for i in range(0, len(suspects), batch_size)]
    pool = decoy_pool(records, rng)
    wanted = decoys_per_batch * len(chunks)
    if wanted > len(pool):
        raise ValueError(f"{wanted} decoys wanted, only {len(pool)} removed lines")
    decoys = rng.sample(pool, wanted)
    batches = []
    for i, chunk in enumerate(chunks):
        batch = list(chunk)
        for decoy in decoys[i * decoys_per_batch : (i + 1) * decoys_per_batch]:
            batch.insert(rng.randint(0, len(batch)), decoy)
        batches.append(batch)
    return batches


KEPT_RULES = """\
An OCR clean-up step kept the lines below in the text of a scanned book, but
they look suspicious: each may be noise rather than the book's text. Noise is
garbled characters (from figures, diagrams, stains or page edges), stray
symbols, page numbers on their own, and running heads (the book or chapter
title printed at the top of every page, usually with a page number). Judge
each line. The lines before and after it are context from the book: use them,
don't judge them.
- "noise": the line is noise and should be removed. Give a reason.
- "keep": the line is the book's text, even with misread characters: prose, a
  chapter or section heading, a table-of-contents or index line, a caption, a
  formula, verse or text in another language. Give no reason.
- "review": you can't tell; a human should decide. Give a reason.
Answer every line exactly once, identified by its spread_number and line_number.
Reply with JSON only, matching this JSON schema:
"""


def build_kept_messages(batch: KeptBatch) -> list[dict[str, str]]:
    """Chat messages for one batch: the rules and the answer schema as the
    system message, the lines as JSON in the user message. Decoys look like
    the other lines; no score is shown."""
    schema = json.dumps(KeptAnswer.model_json_schema(), indent=1)
    lines = [
        {
            "spread_number": line.spread,
            "line_number": line.line,
            "before": list(line.before),
            "text": line.text,
            "after": list(line.after),
        }
        for line in batch
    ]
    return [
        {"role": "system", "content": KEPT_RULES + schema},
        {"role": "user", "content": json.dumps({"lines": lines}, indent=1)},
    ]


@dataclass(frozen=True)
class GoldSpread:
    """A spread's hand-made labels: noise lines the filter kept, and real
    lines it removed."""

    missed_noise: tuple[str, ...]
    wrongly_removed: frozenset[str]


def load_gold(
    gold_dir: Path | None, full_noise_from: Path | None = None
) -> dict[int, GoldSpread]:
    """`missed_noise` and `wrongly_removed` from every
    `spread_NNN.labels.json` in `gold_dir`; `{}` when there's none. With
    `full_noise_from` (a rules run's `.lines.json`), the lines its filter
    removed on a gold spread count as noise too (evaluate.rules_noise)."""
    gold: dict[int, GoldSpread] = {}
    if gold_dir is None:
        return gold
    extra = rules_noise(full_noise_from) if full_noise_from else {}
    for path in sorted(gold_dir.glob("spread_*.labels.json")):
        data = json.loads(path.read_text())
        spread = data["spread"]
        missed = data.get("missed_noise", [])
        wrongly = data.get("wrongly_removed", [])
        if spread in extra:
            missed = with_rules_noise(missed, wrongly, extra[spread])
        gold[spread] = GoldSpread(tuple(missed), frozenset(wrongly))
    return gold


def _verdicts(
    result: GateResult,
) -> dict[tuple[int, int], KeptVerdict | RemovedVerdict]:
    if not isinstance(result, Accepted):
        return {}
    return {(v.spread_number, v.line_number): v for v in result.verdicts}


def summarise_kept(
    batches: list[KeptBatch],
    results: list[GateResult],
    records: list[LineRecord],
    gold: dict[int, GoldSpread],
) -> dict[str, Any]:
    """Counts for the report and the console, and the K-f checks on the gold
    spreads in this note: recall must go up, no real line may be judged
    `noise`, and no decoy may come back `keep`. `review` and unanswered lines
    count as not caught; they are not precision failures."""
    if len(batches) != len(results):
        raise ValueError(f"{len(batches)} batches but {len(results)} results")
    rejected: Counter[str] = Counter()
    verdicts: Counter[str] = Counter()
    decoys: Counter[str] = Counter()
    judged: dict[tuple[int, int], str] = {}
    for batch, result in zip(batches, results, strict=True):
        if not isinstance(result, Accepted):
            rejected[result.kind] += 1
        answers = _verdicts(result)
        for line in batch:
            v = answers.get(line.key)
            verdict = v.verdict if v else "unanswered"
            if line.decoy:
                decoys[verdict] += 1
            else:
                verdicts[verdict] += 1
                judged[line.key] = verdict
    summary: dict[str, Any] = {
        "batches": len(batches),
        "accepted": len(batches) - sum(rejected.values()),
        "rejected": dict(rejected),
        "verdicts": dict(verdicts),
        "decoys": dict(decoys),
    }
    # Score only the gold spreads whose suspects were all sent: a --limit run
    # stops part-way, and a half-judged spread would inflate recall.
    sent = {line.key for batch in batches for line in batch}
    unsent = {s.spread for s in select_suspects(records) if s.key not in sent}
    in_note = {r["spread"] for r in records}
    gold_here = {s: g for s, g in gold.items() if s in in_note and s not in unsent}
    skipped = sorted(s for s in gold if s in in_note and s in unsent)
    if gold_here:
        summary["gold"] = _gold_summary(records, judged, gold_here)
    if skipped:
        summary["gold_not_scored"] = skipped
    summary["checks"] = _checks(summary)
    return summary


def _gold_summary(
    records: list[LineRecord],
    judged: dict[tuple[int, int], str],
    gold: dict[int, GoldSpread],
) -> dict[str, Any]:
    removed = missed = flagged = caught = 0
    real_noise: list[str] = []
    for spread, labels in sorted(gold.items()):
        lines = [r for r in records if r["spread"] == spread]
        removed += sum(
            r["by"] == "noise_filter" and r["text"] not in labels.wrongly_removed
            for r in lines
        )
        missed += len(labels.missed_noise)
        for r in lines:
            verdict = judged.get((spread, r["line"]))
            if verdict is None:
                continue
            if r["text"] in labels.missed_noise:
                flagged += 1
                caught += verdict == "noise"
            elif verdict == "noise":
                real_noise.append(r["text"])
    total = removed + missed
    return {
        "spreads": sorted(gold),
        "noise_lines": total,
        "missed_by_filter": missed,
        "flagged": flagged,
        "caught": caught,
        "recall_before": removed / total if total else None,
        "recall_after": (removed + caught) / total if total else None,
        "real_judged_noise": real_noise,
    }


def _checks(summary: dict[str, Any]) -> dict[str, bool]:
    """K-f's pass/fail checks; a check is absent when it can't be judged."""
    checks: dict[str, bool] = {}
    gold = summary.get("gold")
    if gold and gold["recall_before"] is not None:
        checks["recall_up"] = gold["recall_after"] > gold["recall_before"]
        checks["no_real_line_judged_noise"] = not gold["real_judged_noise"]
    if summary["decoys"]:
        checks["no_decoy_kept"] = summary["decoys"].get("keep", 0) == 0
    return checks


def build_kept_report(
    batches: list[KeptBatch],
    results: list[GateResult],
    records: list[LineRecord],
    gold: dict[int, GoldSpread],
    settings: dict[str, Any],
    usage: UsageLog | None = None,
) -> dict[str, Any]:
    """The kept-line run's report: same layout as the removed-line one."""
    return assemble_report(
        summarise_kept(batches, results, records, gold),
        [[asdict(line) for line in batch] for batch in batches],
        results,
        settings,
        usage.total() if usage else {},
        [usage.for_batch(b) if usage else {} for b in batches],
    )


def format_kept_summary(summary: dict[str, Any]) -> str:
    """A few lines for the console."""

    def counts(c: dict[str, int]) -> str:
        return ", ".join(f"{k} {n}" for k, n in sorted(c.items())) or "none"

    def pct(x: float | None) -> str:
        return "n/a" if x is None else f"{x:.1%}"

    decoys = summary["decoys"]
    total = sum(decoys.values())
    out = [
        f"batches   {summary['accepted']}/{summary['batches']} accepted;"
        f" rejected: {counts(summary['rejected'])}",
        f"verdicts  {counts(summary['verdicts'])}",
        f"decoys    {decoys.get('noise', 0)}/{total} noise ({counts(decoys)})"
        if total
        else "decoys    none",
    ]
    if gold := summary.get("gold"):
        out += [
            f"gold      spreads {', '.join(map(str, gold['spreads']))}:"
            f" {gold['flagged']} of {gold['missed_by_filter']} missed-noise"
            f" lines selected, {gold['caught']} judged noise",
            f"          recall {pct(gold['recall_before'])} →"
            f" {pct(gold['recall_after'])}; real lines judged noise:"
            f" {len(gold['real_judged_noise'])}",
        ]
        out += [f"            - {text!r}" for text in gold["real_judged_noise"]]
    if skipped := summary.get("gold_not_scored"):
        out.append(
            f"gold      not scored, not all their lines sent: spreads"
            f" {', '.join(map(str, skipped))}"
        )
    checks = summary["checks"]
    if checks:
        failed = [name for name, ok in checks.items() if not ok]
        out.append(
            "checks    "
            + ("all passed" if not failed else "FAILED: " + ", ".join(failed))
        )
    return "\n".join(out)
