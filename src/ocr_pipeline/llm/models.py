from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field


def _ensure_not_empty(value: str) -> str:
    if not value.strip():
        raise ValueError("String cannot be empty or whitespace-only")
    return value


NonEmptyStr = Annotated[str, AfterValidator(_ensure_not_empty)]


class BaseVerdict(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    line_number: int = Field(strict=True, gt=0)
    spread_number: int = Field(strict=True, gt=0)


class RestoreVerdict(BaseVerdict):
    verdict: Literal["restore"]
    reason: NonEmptyStr


class ReviewVerdict(BaseVerdict):
    verdict: Literal["review"]
    reason: NonEmptyStr


class NoiseVerdict(BaseVerdict):
    verdict: Literal["noise"]


LlmCandidate = Annotated[
    NoiseVerdict | RestoreVerdict | ReviewVerdict, Field(discriminator="verdict")
]


class LlmAnswer(BaseModel):
    """One full answer from the model: a verdict for each requested line."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    verdicts: tuple[LlmCandidate, ...]


class RejectionKind(StrEnum):
    UNPARSEABLE = "unparseable"  # not JSON
    SCHEMA = "schema"  # JSON, but not a valid answer
    WRONG_LINES = "wrong_lines"  # valid, but not the lines that were requested
    NO_REPLY = "no_reply"  # no reply arrived (network failure after retries)
    HTTP_ERROR = "http_error"  # the server refused the request (4xx, not 429)


@dataclass(frozen=True)
class Accepted:
    """An answer that passed the gate."""

    verdicts: tuple[LlmCandidate, ...]


@dataclass(frozen=True)
class Rejected:
    """An answer the gate refused, with what retries and debugging need."""

    kind: RejectionKind
    message: str
    raw: str


GateResult = Accepted | Rejected
