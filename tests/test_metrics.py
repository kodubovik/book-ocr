import pytest

from ocr_pipeline.metrics import Errors, cer, char_errors, normalise, wer, word_errors


@pytest.mark.parametrize(
    ("output", "gold", "edits"),
    [
        ("kitten", "sitting", 3),
        ("beok", "book", 1),  # one substitution
        ("xbook", "book", 1),  # one deletion, not five mismatches
        ("abc", "abc", 0),
        ("", "abc", 3),
    ],
)
def test_char_errors_count_the_fewest_edits(output: str, gold: str, edits: int) -> None:
    assert char_errors(output, gold) == Errors(edits, len(gold))


def test_cer_divides_by_the_gold_length() -> None:
    assert cer("beok", "book") == 0.25
    # an output much longer than the gold scores over 100%
    assert cer("a b c d", "a") == 6.0


def test_wer_counts_whole_words() -> None:
    assert word_errors("this beok is", "this book is") == Errors(1, 3)
    assert wer("the cat sat", "the cat sat down") == 0.25


def test_whitespace_is_collapsed_but_case_and_punctuation_count() -> None:
    assert normalise("  two\n\nlines\tand  spaces ") == "two lines and spaces"
    assert cer("I am\nhere", "I am here") == 0.0
    assert cer("i am here", "I am here") == pytest.approx(1 / 9)
    assert cer("I am here,", "I am here.") == pytest.approx(1 / 10)


@pytest.mark.parametrize("gold", ["", "  \n "])
def test_an_empty_gold_is_an_error_not_a_score(gold: str) -> None:
    with pytest.raises(ValueError, match="gold text is empty"):
        cer("anything", gold)
    with pytest.raises(ValueError, match="gold text is empty"):
        wer("anything", gold)


def test_adding_errors_pools_them_by_length() -> None:
    # 1/4 and 0/96 pool to 1/100, not to the mean of the two rates
    assert (Errors(1, 4) + Errors(0, 96)).rate == 0.01
