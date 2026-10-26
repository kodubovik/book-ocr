"""Shared domain types that flow between pipeline stages.

Layer 1 (hand-written): SpreadResult and friends go here.
"""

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
