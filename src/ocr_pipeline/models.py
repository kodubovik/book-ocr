"""Shared domain types that flow between pipeline stages.

Layer 1 (hand-written): SpreadResult and friends go here.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SpreadResult:
    page: int
    success: bool
    left: str = ""
    right: str = ""
    error: str = ""

    def to_markdown(self) -> str:
        text: str = ""
        if self.success:
            text += f"\n## Spread {self.page}\n\n"
            text += self.left + "\n" + self.right
        else:
            text += f"\n## Spread {self.page}\n\n_[render failed]_"
        return text
