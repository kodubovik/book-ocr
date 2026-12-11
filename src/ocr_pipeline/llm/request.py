"""What the evaluator sends: the removed lines, decoys, batches and the prompt.

The lines come from `<note>.removed.json`, whose removals the gold labels
can score. Decoys are
real body lines from the note, mixed into each batch: a model that judges
well sends them back as "restore", so they measure what it catches.
"""

import json
import random
import re
from pathlib import Path
from typing import NamedTuple, Protocol, TypeVar

from ocr_pipeline.assemble import record_path
from ocr_pipeline.llm.models import RemovedAnswer

_SPREAD_HEADING = re.compile(r"^## Spread (\d+)$")
_WORD = re.compile(r"[^\W\d_]{2,}")

# A decoy must read as prose: long enough, with enough real words.
DECOY_MIN_CHARS = 60
DECOY_MIN_WORDS = 8


class Judged(Protocol):
    """What the evaluator and the report need from a line in a batch, for
    removed lines (`LineToJudge`) and kept ones (`SuspectLine`) alike."""

    @property
    def key(self) -> tuple[int, int]: ...

    @property
    def decoy(self) -> bool: ...


L = TypeVar("L", bound=Judged)


class LineToJudge(NamedTuple):
    """One line the model judges. `decoy` is never sent to the model."""

    spread: int
    line: int
    text: str
    decoy: bool = False

    @property
    def key(self) -> tuple[int, int]:
        """The id the gate checks: (spread_number, line_number)."""
        return (self.spread, self.line)


Batch = list[LineToJudge]


def load_removed_lines(note: Path) -> list[LineToJudge]:
    """Every removed line in the note's removal record, in file order.
    Collapsed blank lines and lines before the first spread are skipped:
    there's nothing to judge."""
    record = json.loads(record_path(note).read_text())
    lines = [
        LineToJudge(entry["spread"], entry["line"], entry["text"])
        for run in record["runs"]
        for entry in run["removed"]
        if entry["spread"] is not None and entry["text"].strip()
    ]
    keys = [line.key for line in lines]
    if len(keys) != len(set(keys)):
        raise ValueError(f"{record_path(note)}: a (spread, line) appears twice")
    return lines


def decoy_candidates(note_text: str, exclude: set[tuple[int, int]]) -> Batch:
    """Body lines of the note that read as prose, with their spread and
    their line number in the note. Lines whose (spread, line) is already
    taken by a removed line are left out, so every id in a batch is unique."""
    out: Batch = []
    spread: int | None = None
    for lineno, raw in enumerate(note_text.split("\n"), 1):
        m = _SPREAD_HEADING.match(raw)
        if m:
            spread = int(m.group(1))
            continue
        text = raw.strip()
        if (
            spread is None
            or text.startswith("#")
            or len(text) < DECOY_MIN_CHARS
            or len(_WORD.findall(text)) < DECOY_MIN_WORDS
            or (spread, lineno) in exclude
        ):
            continue
        out.append(LineToJudge(spread, lineno, text, decoy=True))
    return out


def build_batches(
    removed: list[LineToJudge],
    note_text: str,
    *,
    batch_size: int,
    decoys_per_batch: int,
    seed: int,
) -> list[Batch]:
    """Cut the removed lines into batches of `batch_size`, in file order (so
    neighbouring lines stay together), then put `decoys_per_batch` decoys
    into each batch at random places. The same seed gives the same batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    rng = random.Random(seed)
    chunks = [removed[i : i + batch_size] for i in range(0, len(removed), batch_size)]
    pool = decoy_candidates(note_text, {line.key for line in removed})
    wanted = decoys_per_batch * len(chunks)
    if wanted > len(pool):
        raise ValueError(f"{wanted} decoys wanted, only {len(pool)} prose lines")
    decoys = rng.sample(pool, wanted)
    batches = []
    for i, chunk in enumerate(chunks):
        batch = list(chunk)
        for decoy in decoys[i * decoys_per_batch : (i + 1) * decoys_per_batch]:
            batch.insert(rng.randint(0, len(batch)), decoy)
        batches.append(batch)
    return batches


RULES = """\
An OCR clean-up step removed the lines below from a scanned book, because it
judged them to be noise: page numbers, running heads (book or chapter title
with a page number) and garbled characters. Judge each removal:
- "noise": the removal was right. No reason.
- "restore": the line is real body text and should be put back. Give a reason.
- "review": you can't tell; a human should decide. Give a reason.
Answer every line exactly once, identified by its spread_number and line_number.
Reply with JSON only, matching this JSON schema:
"""


def build_messages(batch: Batch) -> list[dict[str, str]]:
    """Chat messages for one batch: the rules and the answer schema as the
    system message, the lines as JSON in the user message. Decoys look
    exactly like the other lines."""
    schema = json.dumps(RemovedAnswer.model_json_schema(), indent=1)
    lines = [
        {"spread_number": line.spread, "line_number": line.line, "text": line.text}
        for line in batch
    ]
    return [
        {"role": "system", "content": RULES + schema},
        {"role": "user", "content": json.dumps({"removed_lines": lines}, indent=1)},
    ]
