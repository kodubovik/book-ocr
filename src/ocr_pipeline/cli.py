"""Command-line entry point: OCR a spread-scanned book PDF into a single
Markdown note.

Each PDF page holds two book pages (left/right, scanned as a spread).
Pipeline per page:
  render at 300 DPI -> split left/right halves with pdftoppm
  -> tesseract each half (TSV mode) -> paragraph-aware text
  -> per-page markdown fragment -> assemble one note
  -> automatically strip running heads / page numbers / gutter junk.

Example:
  ocr-pipeline book.pdf "Books/My Book.md" /tmp/ocr_work \
      --title "My Book" --author "Someone" \
      --source "scanned copy, 1972 edition" --lang eng

Other modes:
  ocr-pipeline --filter-only note.md --dry-run   # preview
  ocr-pipeline --filter-only note.md             # clean in place
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor

from ocr_pipeline.assemble import assemble_note
from ocr_pipeline.noise_filter import cleanup_note
from ocr_pipeline.ocr import process_page
from ocr_pipeline.tools import check_tools, pdf_page_count


def main():
    ap = argparse.ArgumentParser(
        description="OCR a spread-scanned book PDF into a Markdown note.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("pdf", nargs="?", help="source PDF (each page = 2 book pages)")
    ap.add_argument("out_md", nargs="?", help="destination .md path")
    ap.add_argument("work", nargs="?", help="temp working dir (created if missing)")
    ap.add_argument("--pages", type=int, default=None,
                    help="total pages (default: detect via pdfinfo)")
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=None,
                    help="defaults to --pages")
    ap.add_argument("--lang", default="eng", help="tesseract language code")
    ap.add_argument("--title", default=None, help="book title (frontmatter)")
    ap.add_argument("--author", default=None)
    ap.add_argument("--source", default=None, help="provenance line")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--psm", type=int, default=6, help="tesseract page mode")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-header", action="store_true",
                    help="skip frontmatter/title in assembled output")
    ap.add_argument("--filter-only", metavar="FILE",
                    help="clean OCR noise out of an existing assembled note")
    ap.add_argument("--dry-run", action="store_true",
                    help="with --filter-only: only report what would change")
    ap.add_argument("--extra-heads", default="",
                    help="comma-separated extra running-head phrases to strip")
    args = ap.parse_args()

    extra_heads = [h.strip() for h in args.extra_heads.split(",") if h.strip()]

    if args.filter_only:
        path = os.path.abspath(args.filter_only)
        text = open(path).read()
        clean, removed = cleanup_note(text, extra_heads=extra_heads, report=True)
        if args.dry_run:
            print("would remove %d lines:" % len(removed))
            for n, s in removed:
                print("  %5d  %r" % (n, s))
        else:
            open(path, "w").write(clean)
            print("filtered %s: removed %d lines" % (path, len(removed)))
        return

    if not (args.pdf and args.out_md and args.work):
        ap.error("pdf, out_md and work are required unless --filter-only is used")

    check_tools()

    args.pdf = os.path.abspath(args.pdf)
    args.out_md = os.path.abspath(args.out_md)
    args.work = os.path.abspath(args.work)
    os.makedirs(args.work, exist_ok=True)

    n_pages = args.pages or pdf_page_count(args.pdf) or 1
    start = args.start
    end = args.end or n_pages

    if args.title is None:
        args.title = os.path.splitext(os.path.basename(args.pdf))[0]

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(process_page, args, p,
                             os.path.join(args.work, "frag_%03d.txt" % p),
                             args.dpi)
                   for p in range(start, end + 1)]
        for f in futures:
            f.result()

    if start == 1 and end == n_pages and not args.no_header:
        body = assemble_note(args, n_pages, extra_heads)
        with open(args.out_md, "w") as f:
            f.write(body)
    print("done pages %d..%d of %d -> %s" % (start, end, n_pages, args.out_md))
