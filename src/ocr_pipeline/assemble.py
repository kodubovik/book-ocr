"""Assemble per-spread fragments into one Markdown note with frontmatter."""

import datetime

from ocr_pipeline.config import PipelineConfig
from ocr_pipeline.models import SpreadResult
from ocr_pipeline.noise_filter import cleanup_note


def make_header(config: PipelineConfig) -> str:
    today = datetime.date.today().isoformat()
    title = config.title or config.pdf.stem
    lines = ["---"]
    if title:
        lines.append(f"title: {title}")
    if config.author:
        lines.append(f"author: {config.author}")
    lines.append("tags:")
    lines.append("  - book")
    lines.append("  - ocr")
    if config.source:
        lines.append(f"source: {config.source}")
    lines.append(
        f"ocr: tesseract ({config.lang}, {config.dpi} DPI, spreads split "
        "left/right, noise-filtered)"
    )
    lines.append(f"ocr-date: {today}")
    lines.append("---\n")
    if title:
        lines.append(f"# {title}\n")
    if config.author:
        lines.append(f"*{config.author}*\n")
    lines.append(
        "*Machine-OCR of a scanned copy. Each PDF page holds two book\n"
        "pages, read left-then-right; the `## Spread N` headings map to\n"
        "the source PDF pages. Running heads and page numbers are stripped\n"
        "automatically; expect residual OCR noise — verify quotations\n"
        "against the original before citing.*\n"
    )
    return "\n".join(lines)


def assemble_note(
    config: PipelineConfig, n_pages: int, ocr_results: dict[int, SpreadResult]
) -> str:
    """Join the header and every fragment in page order, then noise-filter."""
    parts = [make_header(config)]
    for p in range(1, n_pages + 1):
        parts.append(ocr_results[p].to_markdown())
    body = "\n".join(parts)
    body, _ = cleanup_note(body, extra_heads=config.extra_heads)
    return body
