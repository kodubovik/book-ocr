"""Per-book configuration: book metadata, gold path and the noise rules.

Three layers, merged in order (later wins):
  1. the packaged default (`default_book.toml`): every noise rule, with
     generic values only, no book's own heads;
  2. a book file (`config/<book>.toml`), which overrides only what differs;
  3. command-line flags.
Exception: head lists merge instead of override. Rule 4's `phrases` and
rule 5's `heads` are default + book file + `--extra-heads`.

Relative paths in a book file are relative to the current directory, like
command-line paths.
"""

import re
import tomllib
from collections.abc import Iterable, Mapping
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    model_validator,
)


def _resolve_path(v: Path) -> Path:
    return v.expanduser().resolve()


_Path = Annotated[Path, AfterValidator(_resolve_path)]
_Words = tuple[str, ...]

# (table, key) pairs whose lists merge across layers instead of overriding
MERGED_LISTS = (
    ("head_with_page_marker", "phrases"),
    ("running_head_with_page", "heads"),
)


class _Rule(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: StrictBool  # a TOML true/false only: "yes" or "no" are errors


class SymbolsRule(_Rule):
    """1. Punctuation/symbol-only fragments: "|", "'", "}", ". |"."""

    pattern: re.Pattern[str]


class RomanPageNumberRule(_Rule):
    """2. Bare lowercase roman page numbers on their own line: "ix", "xiv"."""

    pattern: re.Pattern[str]


class PageNumberHeadRule(_Rule):
    """3. Page number + ALL-CAPS running head: "6 A. N, AUTHOR"."""

    pattern: re.Pattern[str]


class HeadWithPageMarkerRule(_Rule):
    """4. A known head with a page marker before or after it:
    "INTRODUCTION xiii", "xiv INTRODUCTION", "BIBLIOGRAPHY 139". The
    pattern's `body` group must equal one of `phrases`, and something
    else must be on the line."""

    pattern: re.Pattern[str]
    phrases: _Words

    @model_validator(mode="after")
    def has_body_group(self) -> Self:
        if "body" not in self.pattern.groupindex:
            raise ValueError("head_with_page_marker.pattern needs a (?P<body>…) group")
        return self


class RunningHeadWithPageRule(_Rule):
    """5. A known running head + its page number on the same line:
    "CHAPTER TITLE ONE 9". A junk prefix matching
    `junk_prefix` is tolerated ("i CHAPTER TITLE FOUR 79")."""

    heads: _Words
    junk_prefix: re.Pattern[str]


class CapsGarbleRule(_Rule):
    """6. Long lines of ALL-CAPS garble from page edges:
    "QRAT BUSSIE LK PTY MERIOR ADMA IVE VOLAN OPRITE DUNER Te". Real
    caps-heavy lines have a lowercase word or structured punctuation."""

    min_length: int = Field(ge=1)
    min_tokens: int = Field(ge=1)
    caps_ratio: float = Field(gt=0, le=1)
    structured_punct: str
    sentence_end: str


class ShortFragmentRule(_Rule):
    """7. Short fragments from page edges: "t", "th", "nS SE", "a Ta le".
    Kept: lines ending in `closing_punct`, and `safe_words`."""

    max_length: int = Field(ge=1)
    closing_punct: str
    safe_words: frozenset[str]


class ShortCapsRule(_Rule):
    """8. Very short ALL-CAPS junk: "G", "Y]", "XII"."""

    max_length: int = Field(ge=1)


class DotLeadersRule(_Rule):
    """9. Dot leaders in table and contents rows, cut out of a kept line:
    "Region A. _.._.----------. 55, 277" -> "Region A 55, 277". Not a
    removal: the line stays, `.lines.json` keeps the OCR text. In a line the
    pattern changed, `separator` ("|" between table cells) goes too."""

    pattern: re.Pattern[str]
    separator: re.Pattern[str]


class Rules(BaseModel):
    """Every noise rule. Rules 1-8 remove lines, tried in this order: the
    first match names the removal. Rule 9 (`dot_leaders`) cleans the kept
    lines instead. Names and order are fixed here; a book file can only
    change a rule's values or switch it off."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    symbols: SymbolsRule
    roman_page_number: RomanPageNumberRule
    page_number_head: PageNumberHeadRule
    head_with_page_marker: HeadWithPageMarkerRule
    running_head_with_page: RunningHeadWithPageRule
    caps_garble: CapsGarbleRule
    short_fragment: ShortFragmentRule
    short_caps: ShortCapsRule
    dot_leaders: DotLeadersRule


class BookConfig(BaseModel):
    """One book. Unset fields fall back to the command's own defaults."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str | None = None
    title: str | None = None
    author: str | None = None
    source: str | None = None
    lang: str | None = None
    pdf: _Path | None = None
    start: int | None = Field(default=None, ge=1)
    end: int | None = Field(default=None, ge=1)
    dpi: int | None = Field(default=None, ge=1)
    psm: int | None = Field(default=None, ge=0, le=13)
    # 1: one book page per scan (the default); 2: a spread, cut in halves
    pages_per_scan: Literal[1, 2] | None = None
    gold_dir: _Path | None = None
    rules: Rules


def _merge(base: dict[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    """`over` on top of `base`: tables merge key by key, anything else is
    replaced, except the head lists (MERGED_LISTS), which are joined."""
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    rules_base, rules_over = base.get("rules", {}), over.get("rules", {})
    for table, key in MERGED_LISTS:
        extra = rules_over.get(table, {}).get(key)
        if extra is not None:
            joined = _unique([*rules_base.get(table, {}).get(key, []), *extra])
            out["rules"][table][key] = joined
    return out


def _unique(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(items))


def default_data() -> dict[str, Any]:
    """The packaged default file, parsed."""
    text = files("ocr_pipeline").joinpath("default_book.toml").read_text()
    return tomllib.loads(text)


def load_book(path: Path | None = None, extra_heads: Iterable[str] = ()) -> BookConfig:
    """The default, with the book file at `path` (if any) on top, and
    `extra_heads` added to rule 4's phrases. Raises ValueError (pydantic's
    ValidationError, or a TOML error) for a bad file."""
    data = default_data()
    if path is not None:
        data = _merge(data, tomllib.loads(path.read_text()))
    heads = [h.strip() for h in extra_heads if h.strip()]
    if heads:
        data = _merge(data, {"rules": {"head_with_page_marker": {"phrases": heads}}})
    return BookConfig.model_validate(data)


@cache
def default_rules() -> Rules:
    """The packaged default's rules alone (no book file)."""
    return load_book().rules


def to_toml(book: BookConfig) -> str:
    """The merged config as TOML, each rule headed by what it does. For
    `ocr-pipeline config`: shows every rule in effect for a book."""
    data = book.model_dump(mode="json", exclude={"rules"}, exclude_none=True)
    out = [f"{k} = {_toml_value(v)}" for k, v in data.items()]
    for name in Rules.model_fields:
        rule = getattr(book.rules, name)
        doc = " ".join((type(rule).__doc__ or "").split())
        out += ["", f"# {doc}", f"[rules.{name}]"]
        for key, value in rule.model_dump(mode="json").items():
            if isinstance(value, list) and key == "safe_words":
                value = sorted(value)
            out.append(f"{key} = {_toml_value(value)}")
    return "\n".join(out) + "\n"


def _toml_value(v: object) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int | float):
        return repr(v)
    if isinstance(v, str):
        if "'" not in v and "\n" not in v:
            return f"'{v}'"  # literal string: backslashes stay as written
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TypeError(f"no TOML for {type(v).__name__}")
