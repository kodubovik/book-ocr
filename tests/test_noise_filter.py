import re
import string

import pytest
from hypothesis import given
from hypothesis import strategies as st
from sample_book import EXAMPLE, SAMPLE_RULES

from ocr_pipeline.book import load_book
from ocr_pipeline.noise_filter import (
    cleanup_note,
    collapse_blank_runs,
    filter_note,
    is_noise_line,
)

# the sample book's rules (config/example.toml on the packaged default)
R = SAMPLE_RULES
_SYMBOLS = R.symbols.pattern
_ROMAN_NUM = R.roman_page_number.pattern
_NUM_HEAD = R.page_number_head.pattern
NOISE_HEAD_PHRASES = list(R.head_with_page_marker.phrases)
NOISE_RUNNING_HEADS = list(R.running_head_with_page.heads)
SAFE_SHORT_WORDS = R.short_fragment.safe_words


@pytest.mark.parametrize(
    "line",
    [
        # 1. punctuation/symbol-only fragments
        "|",
        "'",
        "}",
        ". |",
        # 2. bare lowercase roman page numbers
        "ix",
        "xiv",
        # 3. page number + ALL-CAPS running head
        "6 A. N. AUTHOR",
        # 4. known head with a page marker
        "INTRODUCTION xiii",
        "xiv INTRODUCTION",
        "BIBLIOGRAPHY 139",
        # 5. book running head + page number, with tolerated junk prefix
        "MY BOOK TITLE 9",
        "i CHAPTER ONE, THE START 79",
        # 6. caps garble from page edges
        "QRAT BUSSIE LK PTY MERIOR ADMA IVE VOLAN OPRITE DUNER Te",
        # 7. short edge fragments
        "t",
        "th",
        "nS SE",
        "a Ta le",
        "I ee",
        # 8. very short all-caps junk
        "G",
        "Y]",
        "XII",
    ],
)
def test_noise_lines_are_detected(line: str) -> None:
    assert is_noise_line(line, R)


# --- Strategies: one generator per noise rule in `is_noise_line` -----------

_STRUCTURAL = ("#", "*", "!", "[")  # never noise, see is_noise_line

# 1. symbol-only fragments. `[^A-Za-z0-9]` alone would also give "\n" (which
#    splits the "line" in two), accented letters and control characters, so
#    the alphabet is limited to the punctuation OCR actually leaves behind.
symbols = st.from_regex(
    _SYMBOLS, fullmatch=True, alphabet=string.punctuation + " ‘’“”—•"
).filter(lambda s: s.strip() != "" and not s.strip().startswith(_STRUCTURAL))
# 2. bare lowercase roman page numbers
bare_roman_num = st.from_regex(_ROMAN_NUM, fullmatch=True)
# 3. page number + ALL-CAPS head; re.ASCII keeps \d to 0-9 (Unicode digits
#    would match too, but look nothing like OCR output)
#    The filter sees stripped lines, and "00 A. " no longer matches once
#    stripped, so only lines that still match after stripping are kept.
num_head = (
    st.from_regex(re.compile(_NUM_HEAD.pattern, re.ASCII), fullmatch=True)
    .map(str.strip)
    .filter(lambda s: _NUM_HEAD.match(s) is not None)
)

page_number = st.integers(min_value=1, max_value=999).map(str)
# _PAGE_TRAIL's marker classes accept X V I only, not L (NF-4)
roman_marker = st.from_regex(r"[IVXivx]{1,6}", fullmatch=True)

# 4. known head with a page marker after it (number, roman, stray quote) or a
#    roman one before it (_PAGE_TRAIL's prefix takes roman numerals only)
noise_head_phrases = st.sampled_from(NOISE_HEAD_PHRASES)
head_trail = st.one_of(page_number, roman_marker, st.sampled_from(["'", "’"]))
noise_head = st.one_of(
    st.tuples(noise_head_phrases, head_trail).map(lambda t: f"{t[0]} {t[1]}"),
    st.tuples(roman_marker, noise_head_phrases)
    # a leading marker before a phrase ending in "Y" isn't caught (NF-5)
    .filter(lambda t: not t[1].endswith("Y"))
    .map(lambda t: f"{t[0]} {t[1]}"),
)

# 5. book running head + page number, optionally after a "xvi " junk prefix
noise_running_heads = st.sampled_from(NOISE_RUNNING_HEADS)
noise_running_head = st.tuples(
    st.from_regex(r"[xvi]{1,4}", fullmatch=True),
    noise_running_heads,
    page_number,
    st.booleans(),
).map(lambda t: f"{t[0]} {t[1]} {t[2]}" if t[3] else f"{t[1]} {t[2]}")


# 6. caps garble: >= 28 chars, >= 3 tokens, no lowercase-only token, at least
#    one mixed-case token, >= 75% capitals, none of _GARBLE_PUNCT
@st.composite
def caps_garble(draw: st.DrawFn) -> str:
    caps = st.text(alphabet=string.ascii_uppercase, min_size=3, max_size=7)
    tokens = draw(st.lists(caps, min_size=7, max_size=10))
    mixed = draw(st.sampled_from(string.ascii_uppercase)) + draw(
        st.sampled_from(string.ascii_lowercase)
    )
    tokens.insert(draw(st.integers(0, len(tokens))), mixed)
    return " ".join(tokens)


# 7. short edge fragments: <= 8 chars, a lowercase letter or digit, no
#    closing punctuation, not one of SAFE_SHORT_WORDS
short_fragment = (
    st.text(alphabet=string.ascii_letters + string.digits + " ", max_size=8)
    .map(str.strip)
    .filter(
        lambda s: (
            s != ""
            and re.search(r"[a-z0-9]", s) is not None
            and s.lower().strip(" .") not in SAFE_SHORT_WORDS
        )
    )
)
# 8. very short all-caps junk: "G", "Y]", "XII"
short_caps = st.from_regex(r"[A-Z][A-Z\])]{0,3}", fullmatch=True)

noise_line = st.one_of(
    symbols,
    bare_roman_num,
    num_head,
    noise_head,
    noise_running_head,
    caps_garble(),
    short_fragment,
    short_caps,
)


@given(noise_line)
def test_generated_noise_lines_are_noise(line: str) -> None:
    """Checks the strategies, not the filter: every generated line must be
    one the filter really removes, or the properties test the wrong inputs."""
    assert is_noise_line(line.strip(), R)


@pytest.mark.parametrize(
    "line",
    [
        "",
        # Markdown structure is never noise
        "# Heading",
        "*emphasis*",
        "![image](x.png)",
        "[link](x)",
        # real prose and real short words
        "The left page has a sentence.",
        "A complete sentence, with commas.",
        "He said.",
        "and",
        "ok",
        # caps-heavy but genuine content
        "Harbour University JANE Q. EDITOR",
        "P.O. Box 17, 3300 AA Dordrecht",
        # a table-of-contents row and a bare head without a page marker
        "IV. CHAPTER ONE, THE START 15",
        "INTRODUCTION",
    ],
)
def test_real_lines_are_kept(line: str) -> None:
    assert not is_noise_line(line, R)


def test_extra_heads_extend_the_known_heads() -> None:
    line = "OTHER TITLE 42"
    assert not is_noise_line(line, R)
    assert is_noise_line(line, load_book(EXAMPLE, ["OTHER TITLE"]).rules)


def test_cleanup_note_removes_noise_and_reports_it() -> None:
    text = "Real sentence one.\nINTRODUCTION xiii\nReal sentence two."
    clean, removed = cleanup_note(text)
    assert clean == "Real sentence one.\nReal sentence two."
    assert removed == [(2, "INTRODUCTION xiii")]


def test_cleanup_note_keeps_frontmatter_untouched() -> None:
    text = "---\ntitle: X\nG\n---\nG\nBody text here."
    clean, removed = cleanup_note(text)
    assert clean == "---\ntitle: X\nG\n---\nBody text here."
    assert removed == [(5, "G")]


def test_cleanup_note_keeps_blank_runs() -> None:
    clean, removed = cleanup_note("First line here.\n\n|\n\n\nSecond line here.")
    assert clean == "First line here.\n\n\n\nSecond line here."
    assert removed == [(3, "|")]


def test_collapse_blank_runs_keeps_one_empty_line_per_run() -> None:
    clean, removed = collapse_blank_runs("A.\n\n\n\nB.\n\nC.")
    assert clean == "A.\n\nB.\n\nC."
    assert removed == [(3, ""), (4, "")]


def test_collapse_blank_runs_keeps_lines_of_spaces() -> None:
    assert collapse_blank_runs("A.\n \n \nB.") == ("A.\n \n \nB.", [])


def test_filter_note_reports_blank_lines_by_their_number_in_the_input() -> None:
    clean, removed = filter_note("First line here.\n\n|\n\n\nSecond line here.")
    assert clean == "First line here.\n\nSecond line here."
    assert removed == [(3, "|"), (4, ""), (5, "")]


def test_filter_note_can_leave_blank_lines_alone() -> None:
    text = "First line here.\n\n|\n\n\nSecond line here."
    assert filter_note(text, remove_blank_lines=False) == cleanup_note(text)


def test_cleanup_note_uses_the_books_rules() -> None:
    text = "Body text here.\nMY BOOK TITLE 42"
    assert cleanup_note(text) == (text, [])  # the default has no running heads
    clean, removed = cleanup_note(text, R)
    assert clean == "Body text here."
    assert removed == [(2, "MY BOOK TITLE 42")]


# --- Notes: noise mixed with the lines cleanup_note must keep ---------------

# Lines the filter keeps: prose, real short words, caps-heavy content, a TOC
# row, Markdown structure (the same kinds as test_real_lines_are_kept)
real_line = st.sampled_from(
    [
        "The left page has a sentence.",
        "A complete sentence, with commas.",
        "He said.",
        "and",
        "Harbour University JANE Q. EDITOR",
        "IV. CHAPTER ONE, THE START 15",
        "INTRODUCTION",
        "## Spread 3",
        "# Heading",
        "*emphasis*",
    ]
)
# blank lines matter: cleanup_note treats them specially
blank_line = st.sampled_from(["", " "])
# a run of 2-4 empty lines as one item: joined with "\n" it yields 3-5
# newlines in a row, the case the blank-run collapse acts on. Random
# blank_line items rarely line up like this within 100 examples.
blank_run = st.integers(2, 4).map(lambda n: "\n" * (n - 1))
frontmatter = st.sampled_from(["", "---\ntitle: X\nG\n---\n"])

notes = st.tuples(
    frontmatter,
    st.lists(st.one_of(noise_line, real_line, blank_line, blank_run), max_size=20),
).map(lambda t: t[0] + "\n".join(t[1]))


@given(notes)
def test_removed_lines_are_the_input_lines_at_those_numbers(note: str) -> None:
    """Nothing invented: every (lineno, line) in the record is exactly the
    input's line at that number."""
    clean, removed = cleanup_note(note, R)
    note_lines = note.split("\n")
    for lineno, line in removed:
        assert line == note_lines[lineno - 1]


@given(notes)
def test_cleaning_twice_changes_nothing(note: str) -> None:
    """Idempotent: filtering the clean output again changes nothing."""
    clean, _ = cleanup_note(note, R)
    clean_second, removed_second = cleanup_note(clean, R)
    assert clean == clean_second
    assert removed_second == []


@given(notes)
def test_input_minus_removed_lines_is_the_clean_text(note: str) -> None:
    """Reconstruction: the input's lines, minus the removed ones, are exactly
    the clean text."""
    clean, removed = cleanup_note(note, R)
    note_lines = note.split("\n")
    reconstructed = []
    for lineno, raw in enumerate(note_lines, 1):
        if lineno not in (line for line, _ in removed):
            reconstructed.append(raw)
    assert "\n".join(reconstructed) == clean


# --- filter_note: the same reconstruction, with blank-run collapsing on -----


@given(notes)
def test_filter_note_input_minus_removed_lines_is_the_clean_text(note: str) -> None:
    """Noise and collapsed blank lines together: the input's lines, minus
    every recorded one, are exactly the clean text."""
    clean, removed = filter_note(note, R)
    gone = {n for n, _ in removed}
    lines = note.split("\n")
    assert [lines[n - 1] for n, _ in removed] == [s for _, s in removed]
    assert "\n".join(s for n, s in enumerate(lines, 1) if n not in gone) == clean
