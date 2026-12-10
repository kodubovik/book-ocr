"""Book config (G1): the packaged default, a book file on top, the merge
rules, load-time checks, and switching noise rules off."""

import tomllib
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from sample_book import EXAMPLE, SAMPLE_BOOK, SAMPLE_RULES
from test_noise_filter import noise_line

from ocr_pipeline import cli
from ocr_pipeline.book import (
    BookConfig,
    Rules,
    default_data,
    default_rules,
    load_book,
    to_toml,
)
from ocr_pipeline.config import AuditConfig, LlmEvalConfig
from ocr_pipeline.noise_filter import cleanup_note, noise_rule

RULE_NAMES = list(Rules.model_fields)
# rules 1-8 remove lines; rule 9 (dot_leaders) cleans kept ones
# (tests/test_dot_leaders.py)
REMOVAL_RULES = [name for name in RULE_NAMES if name != "dot_leaders"]

# one line each rule catches in the sample book, and nothing earlier does
CAUGHT_BY = {
    "symbols": "|",
    "roman_page_number": "xiv",
    "page_number_head": "6 A. N. AUTHOR",
    "head_with_page_marker": "A. N. AUTHOR 12",
    "running_head_with_page": "MY BOOK TITLE 9",
    "caps_garble": "QRAT BUSSIE LK PTY MERIOR ADMA IVE VOLAN OPRITE DUNER Te",
    "short_fragment": "th",
    "short_caps": "G",
}


def _book(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "book.toml"
    path.write_text(text)
    return path


def _with_off(rules: Rules, off: set[str]) -> Rules:
    return rules.model_copy(
        update={
            name: getattr(rules, name).model_copy(update={"enabled": False})
            for name in off
        }
    )


# --- the default file -------------------------------------------------------


def test_default_has_every_rule_enabled() -> None:
    rules = default_rules()
    assert all(getattr(rules, name).enabled for name in RULE_NAMES)


def test_default_holds_no_book_running_heads() -> None:
    """Running heads are a book's own; they belong in its file, not here."""
    assert default_data()["rules"]["running_head_with_page"]["heads"] == []


# --- merging: heads add up, everything else overrides ----------------------


def test_book_file_adds_heads_and_extra_heads_add_more() -> None:
    book = load_book(EXAMPLE, ["EXTRA HEAD"])
    phrases = book.rules.head_with_page_marker.phrases
    default = default_rules().head_with_page_marker.phrases
    assert phrases == (*default, "A. N. AUTHOR", "EXTRA HEAD")
    assert book.rules.running_head_with_page.heads == (
        "MY BOOK TITLE",
        "CHAPTER ONE, THE START",
    )


def test_a_head_given_twice_is_listed_once(tmp_path: Path) -> None:
    path = _book(tmp_path, '[rules.head_with_page_marker]\nphrases = ["GLOSSARY"]\n')
    phrases = load_book(path, ["GLOSSARY"]).rules.head_with_page_marker.phrases
    assert phrases.count("GLOSSARY") == 1


def test_book_file_overrides_only_what_it_sets(tmp_path: Path) -> None:
    path = _book(
        tmp_path,
        '[rules.short_fragment]\nenabled = false\nsafe_words = ["oh"]\n',
    )
    rules = load_book(path).rules
    assert rules.short_fragment.enabled is False
    assert rules.short_fragment.safe_words == frozenset({"oh"})  # replaced
    assert rules.short_fragment.max_length == default_rules().short_fragment.max_length
    assert rules.caps_garble == default_rules().caps_garble


# --- load-time checks ---------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "colour = 'red'\n",  # unknown key
        "[rules.no_such_rule]\nenabled = true\n",  # unknown rule
        "[rules.symbols]\nfrequency = 2\n",  # unknown key in a rule
        "[rules.symbols]\npattern = '^[a-'\n",  # regex doesn't compile
        "[rules.head_with_page_marker]\npattern = '^(.+) \\d+$'\n",  # no body group
        "[rules.caps_garble]\ncaps_ratio = 1.5\n",  # out of range
        "[rules.short_caps]\nenabled = 'yes'\n",  # not a bool
        "[rules.symbols\n",  # not TOML
        "pages_per_scan = 3\n",  # only 1 or 2
    ],
)
def test_bad_book_file_fails_at_load_time(tmp_path: Path, text: str) -> None:
    with pytest.raises(ValueError):
        load_book(_book(tmp_path, text))


def test_merged_config_prints_as_toml_that_loads_back() -> None:
    text = to_toml(SAMPLE_BOOK)
    assert "# 4. A known head with a page marker" in text
    assert BookConfig.model_validate(tomllib.loads(text)) == SAMPLE_BOOK


# --- switching rules off ------------------------------------------------------


@pytest.mark.parametrize("name", REMOVAL_RULES)
def test_a_disabled_rules_line_is_kept(name: str) -> None:
    line = CAUGHT_BY[name]
    assert noise_rule(line, SAMPLE_RULES) == name
    off = _with_off(SAMPLE_RULES, {name})
    assert noise_rule(line, off) != name


@given(st.lists(noise_line, max_size=20))
def test_all_rules_off_removes_nothing(lines: list[str]) -> None:
    note = "\n".join(lines)
    assert cleanup_note(note, _with_off(SAMPLE_RULES, set(RULE_NAMES))) == (note, [])


@given(st.lists(noise_line, max_size=20), st.sets(st.sampled_from(REMOVAL_RULES)))
def test_fewer_rules_never_remove_more(lines: list[str], off: set[str]) -> None:
    note = "\n".join(lines)
    _, removed_all = cleanup_note(note, SAMPLE_RULES)
    _, removed_some = cleanup_note(note, _with_off(SAMPLE_RULES, off))
    assert set(removed_some) <= set(removed_all)


# --- the CLI: flags over the book file over the default -----------------------


def _data(**flags: object) -> dict[str, object]:
    return {k: v for k, v in flags.items() if v is not None}


def test_run_takes_book_fields_and_flags_win(tmp_path: Path) -> None:
    pdf = tmp_path / "b.pdf"
    path = _book(tmp_path, f'title = "Book"\nlang = "deu"\npdf = "{pdf}"\n')
    ap = cli._prepare_args()
    data = cli._with_book(ap, "run", _data(book=str(path), lang="eng"))
    assert data["title"] == "Book"
    assert data["pdf"] == pdf
    assert data["lang"] == "eng"
    assert isinstance(data["rules"], Rules)
    assert "book" not in data


def test_pages_per_scan_comes_from_the_book_and_the_flag_wins(tmp_path: Path) -> None:
    path = _book(tmp_path, "pages_per_scan = 2\n")
    ap = cli._prepare_args()
    assert cli._with_book(ap, "run", _data(book=str(path)))["pages_per_scan"] == 2
    data = cli._with_book(ap, "run", _data(book=str(path), pages_per_scan=1))
    assert data["pages_per_scan"] == 1
    assert "pages_per_scan" not in cli._with_book(ap, "run", _data())  # default: 1


def test_gold_commands_take_the_books_gold_dir(tmp_path: Path) -> None:
    ap = cli._prepare_args()
    with_gold = _book(tmp_path, 'gold_dir = "gold/x"\n')
    data = cli._with_book(ap, "llm-eval", _data(book=str(with_gold)))
    assert data["gold_dir"] == (Path.cwd() / "gold/x").resolve()
    flag = cli._with_book(ap, "audit", _data(book=str(with_gold), gold_dir="g"))
    assert flag["gold_dir"] == "g"


def test_a_book_without_gold_means_no_gold(tmp_path: Path) -> None:
    """Not the data/gold default: that's another book's gold."""
    ap = cli._prepare_args()
    path = _book(tmp_path, 'title = "No gold"\n')
    assert cli._with_book(ap, "audit", _data(book=str(path)))["gold_dir"] is None
    assert "gold_dir" not in cli._with_book(ap, "audit", {})


def test_gold_comes_only_from_the_book_or_a_path(tmp_path: Path) -> None:
    """BK-1: no data/gold default; a gold folder holds one book's gold."""
    assert LlmEvalConfig.model_fields["gold_dir"].default is None
    assert AuditConfig.model_fields["gold_dir"].default is None


@pytest.mark.parametrize("book", [None, 'title = "No gold"\n'])
def test_eval_without_gold_is_one_plain_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], book: str | None
) -> None:
    ap = cli._prepare_args()
    flags = _data(book=str(_book(tmp_path, book)) if book else None)
    with pytest.raises(SystemExit):
        cli._with_book(ap, "eval", flags)
    err = capsys.readouterr().err
    assert "eval needs gold: pass --book <file> with gold_dir, or a gold folder" in err


def test_eval_takes_a_gold_folder_or_the_books(tmp_path: Path) -> None:
    ap = cli._prepare_args()
    assert cli._with_book(ap, "eval", _data(gold_dir="g"))["gold_dir"] == "g"
    with_gold = _book(tmp_path, 'gold_dir = "gold/x"\n')
    data = cli._with_book(ap, "eval", _data(book=str(with_gold)))
    assert data["gold_dir"] == (Path.cwd() / "gold/x").resolve()


def test_config_command_prints_the_rules(capsys: pytest.CaptureFixture[str]) -> None:
    import sys

    argv = ["ocr-pipeline", "config", "--book", str(EXAMPLE), "--extra-heads", "X"]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", argv)
        cli.main()
    out = capsys.readouterr().out
    assert "[rules.running_head_with_page]" in out
    assert "'MY BOOK TITLE'" in out
    assert "'X'" in out
