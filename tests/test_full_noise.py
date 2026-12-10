"""`--full-noise-from` (G3): score a run with the rules off. Gold labels list
only the noise the rules missed; the lines a rules run's filter removed on a
gold spread are noise too, read from that run's `.lines.json`."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from ocr_pipeline.config import LlmEvalConfig
from ocr_pipeline.evaluate import evaluate, rules_noise, with_rules_noise
from ocr_pipeline.llm.kept import GoldSpread, load_gold


def _rec(line: int, spread: int | None, text: str, **kw: object) -> dict[str, object]:
    return {
        "line": line, "spread": spread, "text": text, "ocr": True, "score": 90.0,
        "status": "kept", "by": None, "rule": None, **kw,
    }  # fmt: skip


def _filtered(line: int, spread: int, text: str, by: str = "noise_filter"):  # type: ignore[no-untyped-def]
    return _rec(line, spread, text, status="filtered", by=by, rule="x")


@pytest.fixture
def rules_run(tmp_path: Path) -> Path:
    """A rules run: on spread 1 its filter removed a head, a page number and
    a real line (labelled wrongly removed); a person removed one more line."""
    path = tmp_path / "rules.lines.json"
    lines = [
        _rec(1, None, "title: Sample", ocr=False),
        _filtered(2, 1, "7 A. N. AUTHOR"),
        _filtered(3, 1, "12"),
        _filtered(4, 1, "Real text"),
        _filtered(5, 1, "", by="collapse_blanks"),  # a blank: not noise
        _filtered(6, 1, "Removed by a person", by="human"),  # not the rules'
        _rec(7, 1, "Body line."),
        _filtered(8, 2, "|"),
    ]
    path.write_text(json.dumps({"note": "rules.md", "lines": lines}))
    return path


def test_rules_noise_is_the_filters_removals_per_spread(rules_run: Path) -> None:
    assert rules_noise(rules_run) == {
        1: ["7 A. N. AUTHOR", "12", "Real text"],
        2: ["|"],
    }


def test_labels_gain_the_rules_noise_once_without_real_lines() -> None:
    missed = ["JUNK LINE", "12"]
    extra = ["7 A. N. AUTHOR", "12", "Real text", "7 A. N. AUTHOR"]
    assert with_rules_noise(missed, ["Real text"], extra) == [
        "JUNK LINE", "12", "7 A. N. AUTHOR",
    ]  # fmt: skip


def _gold(tmp_path: Path) -> Path:
    gold = tmp_path / "gold"
    gold.mkdir(parents=True)
    (gold / "spread_001.md").write_text("Body line.\n")
    labels = {
        "spread": 1,
        "missed_noise": ["JUNK LINE"],
        "wrongly_removed": ["Real text"],
    }
    (gold / "spread_001.labels.json").write_text(json.dumps(labels))
    return gold


def _no_rules_note(tmp_path: Path, removed: list[str]) -> Path:
    """A rules-off note: every noise line is still there unless `removed`
    (e.g. by audit) lists it."""
    note = tmp_path / "off.md"
    kept = [
        t
        for t in ["7 A. N. AUTHOR", "JUNK LINE", "Body line.", "12"]
        if t not in removed
    ]
    note.write_text("# Sample\n\n## Spread 1\n\n" + "\n".join(kept) + "\n")
    entries = [{"spread": 1, "line": i, "text": t} for i, t in enumerate(removed, 5)]
    record = {"note": "off.md", "runs": [{"command": "audit", "removed": entries}]}
    (tmp_path / "off.removed.json").write_text(json.dumps(record))
    return note


def test_without_the_option_a_rules_off_run_misses_only_the_labelled_line(
    tmp_path: Path,
) -> None:
    [score] = evaluate(_no_rules_note(tmp_path, []), _gold(tmp_path))
    assert (score.missed_noise, score.recall) == (1, 0.0)


def test_with_it_every_noise_line_on_the_gold_spread_counts(
    tmp_path: Path, rules_run: Path
) -> None:
    gold = _gold(tmp_path)
    [none] = evaluate(_no_rules_note(tmp_path, []), gold, rules_run)
    assert (none.removed, none.missed_noise, none.recall) == (0, 3, 0.0)
    [some] = evaluate(_no_rules_note(tmp_path, ["7 A. N. AUTHOR"]), gold, rules_run)
    assert (some.removed, some.missed_noise) == (1, 2)
    assert some.recall == pytest.approx(1 / 3)
    assert some.precision == 1.0


def test_the_kept_line_report_gets_the_same_labels(
    tmp_path: Path, rules_run: Path
) -> None:
    gold = load_gold(_gold(tmp_path), rules_run)
    assert gold == {
        1: GoldSpread(("JUNK LINE", "7 A. N. AUTHOR", "12"), frozenset({"Real text"}))
    }
    assert load_gold(_gold(tmp_path / "x"))[1].missed_noise == ("JUNK LINE",)


def test_llm_eval_takes_it_only_with_kept(tmp_path: Path, rules_run: Path) -> None:
    note = tmp_path / "n.md"
    note.write_text("x")
    base = {"note": note, "provider": "deepseek", "full_noise_from": rules_run}
    assert LlmEvalConfig.model_validate({**base, "kept": True}).full_noise_from
    with pytest.raises(ValidationError, match="add --kept"):
        LlmEvalConfig.model_validate(base)
    with pytest.raises(ValidationError, match="does not exist"):
        LlmEvalConfig.model_validate(
            {**base, "kept": True, "full_noise_from": tmp_path / "none.json"}
        )
