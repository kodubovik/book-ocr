import operator
from pathlib import Path
from typing import Annotated, TypedDict

from ocr_pipeline.llm.models import GateResult
from ocr_pipeline.llm.suspect import SuspectLine


class State(TypedDict):
    input_path: Path
    batches: list[tuple[list[tuple[int, int]], list[SuspectLine]]]
    results: Annotated[list[tuple[list[tuple[int, int]], GateResult]], operator.add]
    # noise lines applied automatically from the gate results; str is the reason.
    # Set only by `apply`, so its presence says the audited files were written
    # (to paths derived from input_path)
    removed: list[tuple[SuspectLine, str]]
    # lines the model judged `review`, only listed in M3-2 (M3-3: a person
    # decides); str is the model's reason
    reviewed: list[tuple[SuspectLine, str]]
