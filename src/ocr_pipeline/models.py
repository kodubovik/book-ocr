"""Shared domain types that flow between pipeline stages.

Layer 1 (hand-written): SpreadResult and friends go here.
"""

import unicodedata
from dataclasses import dataclass
from enum import StrEnum


class SpreadStatus(StrEnum):
    SUCCESS = "success"
    ERROR = "error"


@dataclass(frozen=True)
class SpreadResult:
    page: int
    status: SpreadStatus
    left: str = ""
    right: str = ""
    error: str = ""

    def to_markdown(self) -> str:
        text: str = ""
        if self.success:
            text += f"\n## Spread {self.page}\n\n"
            text += self.left + "\n" + self.right
        else:
            text += f"\n## Spread {self.page}\n\n_[failed]_ Reason: [Error Placeholder]"
        return text

    @property
    def success(self) -> bool:
        """Derived property combining left and right text."""
        return self.status == SpreadStatus.SUCCESS

    def __post_init__(self) -> None:
        """Placeholder to handle error case."""
        if self.status is not SpreadStatus.SUCCESS and not self.error:
            raise ValueError(f"{self.status} needs a detail")


@dataclass(frozen=True)
class OcrBox:
    left: int
    top: int
    width: int
    height: int


@dataclass(frozen=True)
class OcrWord:
    text: str
    confidence: float
    box: OcrBox

    @property
    def is_punctuation(self) -> bool:
        """True for a punctuation-only token, such as a TOC leader dot."""
        return all(unicodedata.category(c).startswith("P") for c in self.text)


@dataclass(frozen=True)
class OcrLine:
    paragraph: int
    words: tuple[OcrWord, ...]

    @property
    def text(self) -> str:
        """The printed line, words joined by one space."""
        return " ".join(word.text for word in self.words)

    @property
    def score(self) -> float | None:
        """Lowest word-token confidence; None when the line has no word tokens."""
        return min(
            (word.confidence for word in self.words if not word.is_punctuation),
            default=None,
        )
