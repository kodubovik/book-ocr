"""The generated sample book (`config/example.toml`): the noise rules the
tests run against. Made-up heads, so no real book's text is in the tests."""

from pathlib import Path

from ocr_pipeline.book import BookConfig, load_book

EXAMPLE = Path(__file__).parents[1] / "config" / "example.toml"

SAMPLE_BOOK: BookConfig = load_book(EXAMPLE)
SAMPLE_RULES = SAMPLE_BOOK.rules
