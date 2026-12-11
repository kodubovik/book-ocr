"""Evaluation harness: score a note's spreads against hand-corrected gold.

The gold directory holds, per spread N:
  spread_NNN.md           the text the note should contain (plain text)
  spread_NNN.labels.json  optional: {"spread": N, "missed_noise": [...],
                          "wrongly_removed": [...], "blocks": [...]}; noise
                          entries are whole lines as they appear in the note or
                          the removal record. Each block notes a role, e.g.
                          {"role": "poem", "starts": "first words", "ends":
                          "last words", "lang": "es", "note": "..."}; only
                          `role` and `starts` are required. Blocks are checked,
                          not scored yet (D-6).
Other files (e.g. spread_NNN.layout.md) are ignored.

With `full_noise_from` (a rules run's `.lines.json`), the lines that run's
noise filter removed on each gold spread count as noise labels too: for
scoring a run with the rules off, whose noise the labels never listed
(labels name only the noise the rules missed).

Text accuracy is CER/WER (metrics.py). Cleaning accuracy comes from the
labels and `<note>.removed.json`: a removal counts as wrong when it is
labelled `wrongly_removed`, or when an `audit` run made it and it isn't
labelled `missed_noise` (the labels list the noise the rules missed, so any
other line the model's run removed on a gold spread is a real line). Every
other removal counts as correct.
"""

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ocr_pipeline.assemble import record_path
from ocr_pipeline.metrics import Errors, char_errors, word_errors

_SPREAD_HEADING = re.compile(r"^## Spread (\d+)$", re.MULTILINE)
_GOLD_FILE = re.compile(r"^spread_(\d+)\.md$")
_LABEL_KEYS = {"spread", "missed_noise", "wrongly_removed", "blocks"}
_BLOCK_KEYS = {"role", "starts", "ends", "lang", "note"}


@dataclass(frozen=True)
class SpreadScore:
    spread: int
    chars: Errors
    words: Errors
    removed: int
    wrongly_removed: int
    missed_noise: int
    warnings: tuple[str, ...] = ()

    @property
    def precision(self) -> float | None:
        """Of the lines the filter removed, the share that really was noise."""
        if self.removed == 0:
            return None
        return (self.removed - self.wrongly_removed) / self.removed

    @property
    def recall(self) -> float | None:
        """Of all the noise lines on the spread, the share the filter removed."""
        caught = self.removed - self.wrongly_removed
        if caught + self.missed_noise == 0:
            return None
        return caught / (caught + self.missed_noise)


def split_spreads(note: str) -> dict[int, str]:
    """`## Spread N` sections of a note, without their headings; the header
    before the first spread is dropped."""
    parts = _SPREAD_HEADING.split(note)
    return {int(parts[i]): parts[i + 1] for i in range(1, len(parts), 2)}


def load_removals(note_path: Path) -> dict[int, list[str]]:
    """Removed lines per spread, across every run in the removal record."""
    path = record_path(note_path)
    if not path.exists():
        return {}
    by_spread: dict[int, list[str]] = {}
    for run in json.loads(path.read_text())["runs"]:
        for line in run["removed"]:
            # collapsed blank lines are recorded too, but they aren't removals
            if line["spread"] is not None and line["text"]:
                by_spread.setdefault(line["spread"], []).append(line["text"])
    return by_spread


def load_audit_removals(note_path: Path) -> dict[int, list[str]]:
    """Removed lines per spread, from the record's `audit` runs only."""
    path = record_path(note_path)
    if not path.exists():
        return {}
    by_spread: dict[int, list[str]] = {}
    for run in json.loads(path.read_text())["runs"]:
        if run.get("command") != "audit":
            continue
        for line in run["removed"]:
            if line["spread"] is not None and line["text"]:
                by_spread.setdefault(line["spread"], []).append(line["text"])
    return by_spread


def rules_noise(lines_json: Path) -> dict[int, list[str]]:
    """The OCR lines a rules run's noise filter removed, per spread, from its
    `.lines.json`. Their texts are the OCR text, as a run with the rules off
    shows them. Collapsed blank lines aren't noise and are left out."""
    by_spread: dict[int, list[str]] = {}
    for r in json.loads(lines_json.read_text())["lines"]:
        if (
            r["status"] == "filtered"
            and r["by"] == "noise_filter"
            and r["ocr"]
            and r["spread"] is not None
            and r["text"].strip()
        ):
            by_spread.setdefault(r["spread"], []).append(r["text"])
    return by_spread


def with_rules_noise(
    missed: list[str], wrongly: Iterable[str], extra: list[str]
) -> list[str]:
    """`missed` plus the `extra` noise lines, except real lines the rules
    removed (`wrongly`) and lines already labelled; each line once."""
    skip = {line.strip() for line in [*missed, *wrongly]}
    new = [line for line in extra if line.strip() not in skip]
    return [*missed, *dict.fromkeys(new)]


def score_spread(
    spread: int,
    output: str,
    gold: str,
    labels: dict[str, Any],
    removed: list[str],
    audit_removed: list[str] | None = None,
) -> SpreadScore:
    """`audit_removed`: the part of `removed` that `audit` runs made; each
    one not labelled `missed_noise` (nor already `wrongly_removed`) is wrong."""
    missed: list[str] = labels.get("missed_noise", [])
    wrongly: list[str] = labels.get("wrongly_removed", [])
    blocks: list[dict[str, str]] = labels.get("blocks", [])
    output_lines = {line.strip() for line in output.splitlines()}
    # a labelled missed-noise line that a later step removed (`audit`, M3-2)
    # is in the removal record now: it counts there, not as missed
    still_missed = [line for line in missed if line.strip() in output_lines]
    removed_lines = {line.strip() for line in removed}
    known = {line.strip() for line in [*missed, *wrongly]}
    audit_wrong = [line for line in audit_removed or [] if line.strip() not in known]
    # anchors may point into the gold, or into the output for removed blocks
    either = (" ".join(output.split()), " ".join(gold.split()))
    warnings = (
        [
            f"missed_noise line not in the note or the removal record: {line!r}"
            for line in missed
            if line.strip() not in output_lines and line.strip() not in removed_lines
        ]
        + [
            f"wrongly_removed line not in the removal record: {line!r}"
            for line in wrongly
            if line not in removed
        ]
        + [
            f"audit removed a line not labelled missed_noise: {line!r}"
            for line in audit_wrong
        ]
        + [
            f"block {block['role']!r} {key} not in the gold or the note: {block[key]!r}"
            for block in blocks
            for key in ("starts", "ends")
            if key in block
            and not any(" ".join(block[key].split()) in t for t in either)
        ]
    )
    return SpreadScore(
        spread=spread,
        chars=char_errors(output, gold),
        words=word_errors(output, gold),
        removed=len(removed),
        # only labels the removal record has: a run that didn't remove the
        # line (e.g. one with the rules off) didn't remove it wrongly
        wrongly_removed=sum(line in removed for line in wrongly) + len(audit_wrong),
        missed_noise=len(still_missed),
        warnings=tuple(warnings),
    )


def evaluate(
    note_path: Path, gold_dir: Path, full_noise_from: Path | None = None
) -> list[SpreadScore]:
    """Score every spread that has gold. Raises ValueError for problems in
    the gold or labels, so a broken gold file never turns into a score.
    `full_noise_from`: see the module docstring."""
    spreads = split_spreads(note_path.read_text())
    removals = load_removals(note_path)
    audit_removals = load_audit_removals(note_path)
    extra = rules_noise(full_noise_from) if full_noise_from else {}
    scores = []
    for gold_path in sorted(gold_dir.iterdir()):
        m = _GOLD_FILE.match(gold_path.name)
        if not m:
            continue
        spread = int(m.group(1))
        if spread not in spreads:
            raise ValueError(f"{gold_path.name}: spread {spread} is not in the note")
        labels = _load_labels(gold_path.with_suffix(".labels.json"), spread)
        if spread in extra:
            labels["missed_noise"] = with_rules_noise(
                labels.get("missed_noise", []),
                labels.get("wrongly_removed", []),
                extra[spread],
            )
        try:
            score = score_spread(
                spread,
                spreads[spread],
                gold_path.read_text(),
                labels,
                removals.get(spread, []),
                audit_removals.get(spread, []),
            )
        except ValueError as e:
            raise ValueError(f"{gold_path.name}: {e}") from e
        scores.append(score)
    if not scores:
        raise ValueError(f"no spread_NNN.md gold files in {gold_dir}")
    return scores


def _load_labels(path: Path, spread: int) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    unknown = set(data) - _LABEL_KEYS
    if unknown:
        raise ValueError(f"{path.name}: unknown keys {sorted(unknown)}")
    if data.get("spread", spread) != spread:
        raise ValueError(f"{path.name}: says spread {data['spread']}")
    for i, block in enumerate(data.get("blocks", [])):
        unknown = set(block) - _BLOCK_KEYS
        if unknown:
            raise ValueError(f"{path.name}: block {i}: unknown keys {sorted(unknown)}")
        if not block.get("role") or not block.get("starts"):
            raise ValueError(f"{path.name}: block {i}: needs a role and starts")
    return {k: v for k, v in data.items() if k != "spread"}


def format_report(scores: list[SpreadScore]) -> str:
    """A fixed-width table, one row per spread plus the pooled total."""
    rows = [("spread", "CER", "WER", "removed", "wrong", "missed", "prec", "recall")]
    for s in [*scores, _total(scores)] if len(scores) > 1 else scores:
        label = "total" if s.spread == 0 else str(s.spread)
        rows.append(
            (
                label,
                _pct(s.chars.rate),
                _pct(s.words.rate),
                str(s.removed),
                str(s.wrongly_removed),
                str(s.missed_noise),
                _pct(s.precision),
                _pct(s.recall),
            )
        )
    lines = ["  ".join(cell.rjust(7) for cell in row) for row in rows]
    lines += [f"warning: spread {s.spread}: {w}" for s in scores for w in s.warnings]
    return "\n".join(lines)


def _total(scores: list[SpreadScore]) -> SpreadScore:
    first, *rest = scores
    chars, words = first.chars, first.words
    for s in rest:
        chars, words = chars + s.chars, words + s.words
    return SpreadScore(
        spread=0,
        chars=chars,
        words=words,
        removed=sum(s.removed for s in scores),
        wrongly_removed=sum(s.wrongly_removed for s in scores),
        missed_noise=sum(s.missed_noise for s in scores),
    )


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"
