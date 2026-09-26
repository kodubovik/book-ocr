"""Per-spread OCR: render a PDF page, split it into left/right book pages,
run tesseract on each half and rebuild paragraph-aware text."""
import csv
import io
import os

from ocr_pipeline.tools import PDFTOPPM, TESS, page_size, run


def ocr_tsv(img_path, lang, psm):
    """OCR one half-page image; rebuild paragraphs from tesseract TSV.

    quoting=csv.QUOTE_NONE is critical: OCR text containing straight double
    quotes would otherwise make csv swallow the rest of the TSV as one quoted
    field, leaking raw tab-separated rows into the note.
    """
    r = run([TESS, img_path, "stdout", "-l", lang, "--psm", str(psm), "tsv"])
    if r.returncode != 0:
        return ""
    rows = list(csv.DictReader(io.StringIO(r.stdout), delimiter="\t",
                               quoting=csv.QUOTE_NONE))
    paras = {}
    order = []
    for row in rows:
        text = (row.get("text") or "").strip()
        if not text:
            continue
        try:
            key = (int(row["block_num"]), int(row["par_num"]))
        except (ValueError, KeyError):
            continue
        if key not in paras:
            paras[key] = []
            order.append(key)
        paras[key].append((int(row["line_num"]), int(row["left"]), text))
    out = []
    for key in order:
        per_line = sorted(paras[key], key=lambda t: (t[0], t[1]))
        by_line = {}
        for line_num, x, word in per_line:
            by_line.setdefault(line_num, []).append((x, word))
        joined = []
        for line_num in sorted(by_line):
            words = [w for _, w in sorted(by_line[line_num])]
            joined.append(" ".join(words))
        # stitch hyphenated line breaks: "bio-\nlogy" -> "biology"
        stitched = []
        for i, ln in enumerate(joined):
            if stitched and stitched[-1].endswith("-"):
                prev = stitched[-1][:-1]
                stitched[-1] = prev + ln.lstrip()
            else:
                stitched.append(ln)
        out.append("\n".join(stitched))
    return "\n\n".join(out) + "\n"


def process_page(args, p, frag_path, dpi):
    prefix = os.path.join(args.work, "page_%03d" % p)
    full = prefix + ".png"
    left = prefix + "_L.png"
    right = prefix + "_R.png"
    r = run([PDFTOPPM, "-f", str(p), "-l", str(p), "-r", str(dpi),
             "-png", "-singlefile", args.pdf, prefix])
    if r.returncode != 0 or not os.path.exists(full):
        with open(frag_path, "w") as f:
            f.write("\n## Spread %d\n\n_[render failed]_" % p)
        return
    w, h = page_size(full)
    half = w // 2
    # pdftoppm -x/-y/-W/-H crop from the TOP-LEFT of the rendered page, so
    # these strips are exact halves. (sips crops from the image CENTER — a
    # subtle trap; each "half" ends up containing parts of both book pages.)
    run([PDFTOPPM, "-f", str(p), "-l", str(p), "-r", str(dpi), "-png",
         "-singlefile", "-x", "0", "-y", "0", "-W", str(half), "-H", str(h),
         args.pdf, prefix + "_L"])
    run([PDFTOPPM, "-f", str(p), "-l", str(p), "-r", str(dpi), "-png",
         "-singlefile", "-x", str(half), "-y", "0", "-W", str(w - half),
         "-H", str(h), args.pdf, prefix + "_R"])
    text_l = ocr_tsv(left, args.lang, args.psm)
    text_r = ocr_tsv(right, args.lang, args.psm)
    with open(frag_path, "w") as f:
        f.write("\n## Spread %d\n\n" % p)
        f.write(text_l + "\n" + text_r)
    for path in (full, left, right):
        try:
            os.remove(path)
        except OSError:
            pass
