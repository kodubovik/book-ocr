"""Text-accuracy metrics: character and word error rates against gold text.

The edit distance comes from rapidfuzz; this module owns the definitions,
so the normalisation is visible: whitespace is collapsed before comparing, case and
punctuation count, and the rate is edits divided by the gold length.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein


@dataclass(frozen=True)
class Errors:
    """Edits needed to turn the output into the gold, out of `total` gold units
    (characters or words). Adding two counts pools them, so a total over many
    spreads weighs each spread by its length."""

    edits: int
    total: int

    @property
    def rate(self) -> float:
        return self.edits / self.total

    def __add__(self, other: "Errors") -> "Errors":
        return Errors(self.edits + other.edits, self.total + other.total)


def normalise(text: str) -> str:
    """Collapse every run of whitespace (line breaks, indents) into one space."""
    return " ".join(text.split())


def char_errors(output: str, gold: str) -> Errors:
    return _errors(normalise(output), normalise(gold))


def word_errors(output: str, gold: str) -> Errors:
    return _errors(output.split(), gold.split())


def cer(output: str, gold: str) -> float:
    """Character error rate; 0.0 is a perfect match, and it can exceed 1.0."""
    return char_errors(output, gold).rate


def wer(output: str, gold: str) -> float:
    """Word error rate; 0.0 is a perfect match, and it can exceed 1.0."""
    return word_errors(output, gold).rate


def _errors(output: Sequence[str], gold: Sequence[str]) -> Errors:
    if not gold:
        # nothing to measure against: the gold file is wrong, not the output
        raise ValueError("gold text is empty")
    return Errors(Levenshtein.distance(output, gold), len(gold))
