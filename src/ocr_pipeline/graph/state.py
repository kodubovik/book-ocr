import operator
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from ocr_pipeline.llm.models import GateResult
from ocr_pipeline.llm.suspect import SuspectLine

ReviewAnswer = Literal["remove", "keep", "fix"]

Key = tuple[int, int]


class State(TypedDict):
    input_path: Path
    batches: list[list[SuspectLine]]
    results: Annotated[list[tuple[list[Key], GateResult]], operator.add]
    # Lines judged `remove` by the reviewer
    removed: list[SuspectLine]
    # Lines the model judged `noise` or `review`, with the person's answer
    reviewed: list[tuple[SuspectLine, ReviewAnswer]]
