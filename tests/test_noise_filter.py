import pytest

from ocr_pipeline.noise_filter import NOISE_HEAD_PHRASES, cleanup_note, is_noise_line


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
        "6 A. N, AUTHOR",
        # 4. known head with a page marker
        "INTRODUCTION xiii",
        "xiv INTRODUCTION",
        "BIBLIOGRAPHY 139",
        # 5. book running head + page number, with tolerated junk prefix
        "CHAPTER TITLE ONE 9",
        "i CHAPTER TITLE FOUR 79",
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
    assert is_noise_line(line, NOISE_HEAD_PHRASES)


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
        "Some University A. B. EDITOR",
        "P.O. Box 17, 3300 AA Dordrecht",
        # a table-of-contents row and a bare head without a page marker
        "IV. CHAPTER TITLE TWO 15",
        "INTRODUCTION",
    ],
)
def test_real_lines_are_kept(line: str) -> None:
    assert not is_noise_line(line, NOISE_HEAD_PHRASES)


def test_extra_heads_extend_the_known_heads() -> None:
    line = "MY BOOK TITLE 42"
    assert not is_noise_line(line, NOISE_HEAD_PHRASES)
    assert is_noise_line(line, [*NOISE_HEAD_PHRASES, "MY BOOK TITLE"])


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


def test_cleanup_note_collapses_blank_runs() -> None:
    clean, _ = cleanup_note("First line here.\n\n|\n\n\nSecond line here.")
    assert clean == "First line here.\n\nSecond line here."


def test_cleanup_note_accepts_extra_heads_as_tuple_or_list() -> None:
    text = "Body text here.\nMY BOOK TITLE 42"
    for heads in (("MY BOOK TITLE",), ["MY BOOK TITLE"]):
        clean, removed = cleanup_note(text, heads)
        assert clean == "Body text here."
        assert removed == [(2, "MY BOOK TITLE 42")]
