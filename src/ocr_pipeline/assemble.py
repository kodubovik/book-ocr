"""Assemble per-spread fragments into one Markdown note with frontmatter."""
import datetime
import os

from ocr_pipeline.noise_filter import cleanup_note


def make_header(args):
    today = datetime.date.today().isoformat()
    title = args.title or os.path.splitext(os.path.basename(args.pdf))[0]
    lines = ["---"]
    if title:
        lines.append("title: %s" % title)
    if args.author:
        lines.append("author: %s" % args.author)
    lines.append("tags:")
    lines.append("  - book")
    lines.append("  - ocr")
    if args.source:
        lines.append("source: %s" % args.source)
    lines.append("ocr: tesseract (%s, %d DPI, spreads split left/right, "
                 "noise-filtered)" % (args.lang, args.dpi))
    lines.append("ocr-date: %s" % today)
    lines.append("---\n")
    if title:
        lines.append("# %s\n" % title)
    if args.author:
        lines.append("*%s*\n" % args.author)
    lines.append(
        "*Machine-OCR of a scanned copy. Each PDF page holds two book\n"
        "pages, read left-then-right; the `## Spread N` headings map to\n"
        "the source PDF pages. Running heads and page numbers are stripped\n"
        "automatically; expect residual OCR noise — verify quotations\n"
        "against the original before citing.*\n")
    return "\n".join(lines)


def assemble_note(args, n_pages, extra_heads):
    """Join the header and every fragment in page order, then noise-filter."""
    parts = [make_header(args)]
    for p in range(1, n_pages + 1):
        with open(os.path.join(args.work, "frag_%03d.txt" % p)) as f:
            parts.append(f.read())
    body = "\n".join(parts)
    body, _ = cleanup_note(body, extra_heads=extra_heads)
    return body
