from dataclasses import dataclass


@dataclass(frozen=True)
class SuspectLine:
    """Line suspected to be noise."""

    spread: int
    line: int
    text: str
    before: tuple[str, ...]
    after: tuple[str, ...]
    score: float | None = None
    decoy: bool = False

    @property
    def key(self) -> tuple[int, int]:
        """The id the gate checks: (spread_number, line_number)."""
        return (self.spread, self.line)
