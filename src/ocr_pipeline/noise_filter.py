"""Noise filter: strip running heads, page numbers and OCR gutter junk from
an assembled Markdown note."""

import re
from collections.abc import Sequence

# Running-head phrases that appear at page tops: "INTRODUCTION xiii",
# "xiv INTRODUCTION", "BIBLIOGRAPHY 139", "A. N. AUTHOR"...
# Extend per book with --extra-heads, e.g. --extra-heads "MY BOOK TITLE,AUTHOR X".
NOISE_HEAD_PHRASES = [
    "INTRODUCTION",
    "EDITORIAL PREFACE",
    "GENERAL TABLE OF CONTENTS",
    "BIBLIOGRAPHY",
    "INDEX OF NAMES",
    "GLOSSARY",
    "FOREWORD",
    "A. N. AUTHOR",
    "A. N, AUTHOR",
]

# Book-specific running heads that carry a page number on the SAME line,
# e.g. "CHAPTER TITLE ONE 9". Lines starting with a section
# ordinal ("IV. CHAPTER TITLE TWO 15" from a table of
# contents) are NOT matched and stay untouched.
NOISE_RUNNING_HEADS = [
    "CHAPTER TITLE ONE",
    "CHAPTER TITLE TWO",
    "CHAPTER TITLE THREE",
    "MY BOOK TITLE",
    "CHAPTER TITLE FOUR",
]

# Tiny words that may legitimately stand on their own line.
SAFE_SHORT_WORDS = {
    "a",
    "an",
    "in",
    "if",
    "of",
    "on",
    "to",
    "is",
    "it",
    "or",
    "as",
    "at",
    "be",
    "by",
    "do",
    "go",
    "he",
    "hi",
    "me",
    "my",
    "no",
    "so",
    "up",
    "us",
    "we",
    "and",
    "the",
    "but",
    "for",
    "not",
    "you",
    "with",
    "from",
    "had",
    "has",
    "his",
    "her",
    "was",
    "are",
    "can",
    "may",
    "say",
    "two",
    "one",
    "own",
    "its",
    "etc",
    "ok",
}

_NUM_HEAD = re.compile(r"^\d{1,3} [A-Z][A-Z ,.]{2,}$")
_ROMAN_NUM = re.compile(r"^[ivxl]{2,8}$")
_SYMBOLS = re.compile(r"^[^A-Za-z0-9]{1,8}$")
_PAGE_TRAIL = re.compile(
    r"^(?:[XVIxvi]+ )?(?P<body>.+?)(?P<post>[ XVI0-9.'\u2018\u2019xvi]*)[Y]?$"
)

# Structured/really-typed text keeps these: TOC rows, index rows,
# cataloguing data, addresses ("P.O. Box 17, 3300 AA ..."). Garble never has
# them, except a stray ")" which we allow.
_GARBLE_PUNCT = ".,(;—/"
_CAPS_RATIO = 0.75  # garble is >=75% capitals; real prose (even caps-heavy
#                       lines like title attributions) is below that


def _caps_garble(s: str) -> bool:
    """Long lines of garbled ALL-CAPS text from page edges/gutter skew, e.g.
    "QRAT BUSSIE LK PTY MERIOR ADMA IVE VOLAN OPRITE DUNER Te ...".
    Distinguishing features vs real caps-heavy content ('Some University
    A. B. EDITOR'): garble has no fully-lowercase word, no structured
    punctuation (.,();:—), and ~85% capital letters."""
    if len(s) < 28 or s[-1] in ".,;:!?…":
        return False
    if re.search(f"[{_GARBLE_PUNCT}]", s):
        return False
    tokens = [t for t in s.split() if re.search(r"[A-Za-z]", t)]
    if len(tokens) < 3:
        return False
    if any(re.fullmatch(r"[a-z]+", t) for t in tokens):
        return False  # a real lowercase word: "and", "of", "Some"...
    if not any(re.search(r"[a-z]", t) and re.search(r"[A-Z]", t) for t in tokens):
        return False  # all-caps lines (part titles, running heads) are
    #                      handled by other rules, not this one
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return False
    upper = sum(1 for c in letters if c.isupper())
    return upper / len(letters) >= _CAPS_RATIO


def noise_rule(s: str, head_phrases: list[str]) -> str | None:
    """The name of the rule that makes a body line OCR noise (running head,
    page num, gutter junk), or None. Always None for markdown-structural lines
    ('#', '*', '!', '[' — headings, emphasis, images, links)."""
    if not s or s.startswith(("#", "*", "!", "[")):
        return None
    # 1. punctuation/symbol-only fragments: "|", "'", "'", "}", ". |"
    if _SYMBOLS.match(s):
        return "symbols"
    # 2. bare lowercase roman page numbers: ix, xi, xiv, xx
    if _ROMAN_NUM.match(s):
        return "roman_page_number"
    # 3. page number + ALL-CAPS running head: "6 A. N, AUTHOR"
    if _NUM_HEAD.match(s):
        return "page_number_head"
    # 4. known head with a leading/trailing page marker: "INTRODUCTION xiii",
    #    "xiv INTRODUCTION", "BIBLIOGRAPHY 139", "A. N. AUTHOR '"
    m = _PAGE_TRAIL.match(s)
    if m and m.group("body") in head_phrases and m.group("body") != s:
        return "head_with_page_marker"
    # 5. known running head + page number on the same line (an "i " footnote
    #    marker or similar junk prefix is tolerated: "i CHAPTER TITLE... 79")
    s_head = re.sub(r"^[xvi]+ ", "", s)
    for phrase in NOISE_RUNNING_HEADS:
        if s.startswith(phrase + " ") and s[len(phrase) + 1 :].isdigit():
            return "running_head_with_page"
        if s_head.startswith(phrase + " ") and s_head[len(phrase) + 1 :].isdigit():
            return "running_head_with_page"
    # 6. long caps-garble lines from page edges (see _caps_garble)
    if _caps_garble(s):
        return "caps_garble"
    # 7. short fragments from page edges: "t", "th", "nS SE", "a Ta le",
    #    "I ee" — no sentence-ending punctuation, not a real short word.
    if (
        len(s) <= 8
        and re.search(r"[a-z0-9]", s)
        and s[-1] not in ".,;:!?…\"'\u2019\u201d)}]"
        and s.lower().strip(" .") not in SAFE_SHORT_WORDS
    ):
        return "short_fragment"
    # 8. very short all-caps junk: "G", "Y]", "XII"
    return "short_caps" if len(s) <= 4 and s.isupper() else None


def is_noise_line(s: str, head_phrases: list[str]) -> bool:
    """True when any noise rule matches the line (see noise_rule)."""
    return noise_rule(s, head_phrases) is not None


def cleanup_note(
    text: str, extra_heads: Sequence[str] = ()
) -> tuple[str, list[tuple[int, str]]]:
    """Filter OCR noise lines out of an assembled note. Returns
    (clean_text, removed_list) with 1-based line numbers.
    Preserves YAML frontmatter, headings and every blank line: blank lines
    aren't noise (collapsing them is collapse_blank_runs, a separate step)."""
    head_phrases = NOISE_HEAD_PHRASES + list(extra_heads)
    lines = text.split("\n")
    out = []
    removed: list[tuple[int, str]] = []
    in_frontmatter = False
    for lineno, raw in enumerate(lines, 1):
        s = raw.strip()
        if lineno == 1 and s == "---":
            in_frontmatter = True
            out.append(raw)
            continue
        if in_frontmatter:
            out.append(raw)
            if s == "---":
                in_frontmatter = False
            continue
        if is_noise_line(s, head_phrases):
            removed.append((lineno, raw))
            continue
        out.append(raw)
    return "\n".join(out), removed


def collapse_blank_runs(text: str) -> tuple[str, list[tuple[int, str]]]:
    """Shrink each run of empty lines to one. Returns (text, removed_list)
    with 1-based line numbers in `text`, like cleanup_note. Lines holding
    only spaces aren't empty and stay."""
    out: list[str] = []
    removed: list[tuple[int, str]] = []
    for lineno, raw in enumerate(text.split("\n"), 1):
        if raw == "" and out and out[-1] == "":
            removed.append((lineno, raw))
            continue
        out.append(raw)
    return "\n".join(out), removed


def filter_note(
    text: str, extra_heads: Sequence[str] = (), *, remove_blank_lines: bool = True
) -> tuple[str, list[tuple[int, str]]]:
    """cleanup_note, then (unless remove_blank_lines is False)
    collapse_blank_runs. Every removed line, noise or blank, is reported by
    its line number in `text`."""
    clean, removed = cleanup_note(text, extra_heads)
    if not remove_blank_lines:
        return clean, removed
    clean, blanks = collapse_blank_runs(clean)
    # cleanup_note keeps every other line in order, so line k of `clean` is
    # the k-th line of `text` that wasn't removed
    gone = {n for n, _ in removed}
    kept = [n for n in range(1, text.count("\n") + 2) if n not in gone]
    return clean, sorted(removed + [(kept[n - 1], s) for n, s in blanks])
