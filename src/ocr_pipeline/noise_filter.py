"""Noise filter: strip running heads, page numbers and OCR gutter junk from
an assembled Markdown note."""

import re

from ocr_pipeline.book import CapsGarbleRule, Rules, default_rules


def _caps_garble(s: str, rule: CapsGarbleRule) -> bool:
    """Long lines of garbled ALL-CAPS text from page edges/gutter skew, e.g.
    "QRAT BUSSIE LK PTY MERIOR ADMA IVE VOLAN OPRITE DUNER Te".
    Distinguishing features vs real caps-heavy content ('Harbour University
    JANE Q. EDITOR'): garble has no fully-lowercase word, no structured
    punctuation (.,();:—), and ~85% capital letters."""
    if len(s) < rule.min_length or s[-1] in rule.sentence_end:
        return False
    if any(c in rule.structured_punct for c in s):
        return False
    tokens = [t for t in s.split() if re.search(r"[A-Za-z]", t)]
    if len(tokens) < rule.min_tokens:
        return False
    if any(re.fullmatch(r"[a-z]+", t) for t in tokens):
        return False  # a real lowercase word: "and", "of", "Harbour"...
    if not any(re.search(r"[a-z]", t) and re.search(r"[A-Z]", t) for t in tokens):
        return False  # all-caps lines (part titles, running heads) are
    #                      handled by other rules, not this one
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return False
    upper = sum(1 for c in letters if c.isupper())
    return upper / len(letters) >= rule.caps_ratio


def noise_rule(s: str, rules: Rules) -> str | None:
    """The name of the first enabled rule that makes a body line OCR noise
    (running head, page num, gutter junk), or None. Always None for
    markdown-structural lines ('#', '*', '!', '[' — headings, emphasis,
    images, links). What each rule catches: `default_book.toml`."""
    if not s or s.startswith(("#", "*", "!", "[")):
        return None
    r = rules
    if r.symbols.enabled and r.symbols.pattern.match(s):
        return "symbols"
    if r.roman_page_number.enabled and r.roman_page_number.pattern.match(s):
        return "roman_page_number"
    if r.page_number_head.enabled and r.page_number_head.pattern.match(s):
        return "page_number_head"
    head = r.head_with_page_marker
    m = head.pattern.match(s) if head.enabled else None
    if m and m.group("body") in head.phrases and m.group("body") != s:
        return "head_with_page_marker"
    running = r.running_head_with_page
    if running.enabled:
        s_head = running.junk_prefix.sub("", s, count=1)
        for phrase in running.heads:
            for line in (s, s_head):
                if line.startswith(phrase + " ") and line[len(phrase) + 1 :].isdigit():
                    return "running_head_with_page"
    if r.caps_garble.enabled and _caps_garble(s, r.caps_garble):
        return "caps_garble"
    frag = r.short_fragment
    if (
        frag.enabled
        and len(s) <= frag.max_length
        and re.search(r"[a-z0-9]", s)
        and s[-1] not in frag.closing_punct
        and s.lower().strip(" .") not in frag.safe_words
    ):
        return "short_fragment"
    caps = r.short_caps
    if caps.enabled and len(s) <= caps.max_length and s.isupper():
        return "short_caps"
    return None


def is_noise_line(s: str, rules: Rules) -> bool:
    """True when any enabled noise rule matches the line (see noise_rule)."""
    return noise_rule(s, rules) is not None


def clean_line(raw: str, rules: Rules) -> str:
    """`raw` with its dot leaders cut out (rule 9, `dot_leaders`); unchanged
    when the rule is off or nothing matches. Markdown-structural lines are
    never touched, as in noise_rule."""
    rule = rules.dot_leaders
    if not rule.enabled or raw.lstrip().startswith(("#", "*", "!", "[")):
        return raw
    clean = rule.pattern.sub(" ", raw)
    if clean == raw:
        return raw
    return rule.separator.sub(" ", clean).strip()


def clean_lines(text: str, rules: Rules | None = None) -> tuple[str, int]:
    """clean_line on every line after the YAML frontmatter, for a note with
    no `.lines.json`. Returns the text and how many lines changed."""
    rules = rules or default_rules()
    out: list[str] = []
    changed = 0
    in_frontmatter = False
    for lineno, raw in enumerate(text.split("\n"), 1):
        if lineno == 1 and raw.strip() == "---":
            in_frontmatter = True
        elif in_frontmatter:
            in_frontmatter = raw.strip() != "---"
        else:
            new = clean_line(raw, rules)
            changed += new != raw
            raw = new
        out.append(raw)
    return "\n".join(out), changed


def cleanup_note(
    text: str, rules: Rules | None = None
) -> tuple[str, list[tuple[int, str]]]:
    """Filter OCR noise lines out of an assembled note. Returns
    (clean_text, removed_list) with 1-based line numbers.
    Preserves YAML frontmatter, headings and every blank line: blank lines
    aren't noise (collapsing them is collapse_blank_runs, a separate step).
    `rules`: the book's noise rules; None = the packaged default."""
    rules = rules or default_rules()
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
        if is_noise_line(s, rules):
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
    text: str, rules: Rules | None = None, *, remove_blank_lines: bool = True
) -> tuple[str, list[tuple[int, str]]]:
    """cleanup_note, then (unless remove_blank_lines is False)
    collapse_blank_runs. Every removed line, noise or blank, is reported by
    its line number in `text`."""
    clean, removed = cleanup_note(text, rules)
    if not remove_blank_lines:
        return clean, removed
    clean, blanks = collapse_blank_runs(clean)
    # cleanup_note keeps every other line in order, so line k of `clean` is
    # the k-th line of `text` that wasn't removed
    gone = {n for n, _ in removed}
    kept = [n for n in range(1, text.count("\n") + 2) if n not in gone]
    return clean, sorted(removed + [(kept[n - 1], s) for n, s in blanks])
