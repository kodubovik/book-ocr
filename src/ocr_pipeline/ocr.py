"""Per-spread OCR: render a PDF page, split it into left/right book pages
(or keep it whole when it holds one book page),
run tesseract on each half and turn its TSV into lines."""

import contextlib
import csv
import io
import subprocess
from collections.abc import Iterable, Sequence
from pathlib import Path

from ocr_pipeline.config import PipelineConfig
from ocr_pipeline.models import OcrBox, OcrLine, OcrWord, SpreadResult, SpreadStatus
from ocr_pipeline.tools import PDFTOPPM, TESS, ToolError, page_size, run


def ocr_tsv(img_path: Path | str, lang: str, psm: int | str) -> tuple[OcrLine, ...]:
    """OCR one half-page image into lines: the tesseract adapter.

    quoting=csv.QUOTE_NONE is critical: OCR text containing straight double
    quotes would otherwise make csv swallow the rest of the TSV as one quoted
    field, leaking raw tab-separated rows into the note.
    """
    r = run([TESS, img_path, "stdout", "-l", lang, "--psm", str(psm), "tsv"], True)
    return _tsv_to_ocr_lines(
        csv.DictReader(io.StringIO(r.stdout), delimiter="\t", quoting=csv.QUOTE_NONE)
    )


def _parse_word_row(row: dict[str, str]) -> tuple[tuple[int, int], int, OcrWord]:
    """Parse one TSV word row into its paragraph id, line number and word.

    All TSV parsing happens here, so a malformed row fails with just that row
    in the message. Tesseract's ids are returned for grouping only; they stay
    out of the types.
    """
    try:
        box = OcrBox(
            int(row["left"]), int(row["top"]), int(row["width"]), int(row["height"])
        )
        word = OcrWord(row["text"].strip(), float(row["conf"]), box)
        return (int(row["block_num"]), int(row["par_num"])), int(row["line_num"]), word
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise ToolError(f"malformed TSV row {row}: {e!r}") from e


def _tsv_to_ocr_lines(rows: Iterable[dict[str, str]]) -> tuple[OcrLine, ...]:
    """Turn tesseract TSV rows into lines, in reading order.

    Rows without text (tesseract's page, block and line rows) are skipped.
    Paragraphs are renumbered 1, 2, 3... per page side, and each line's words
    are ordered left to right.
    """
    groups: dict[tuple[int, int], list[OcrWord]] = {}
    prev_paragraph_id: tuple[int, int] | None = None
    paragraph = 0
    for row in rows:
        if not (row.get("text") or "").strip():
            continue
        paragraph_id, line_num, word = _parse_word_row(row)
        if paragraph_id != prev_paragraph_id:
            paragraph += 1
            prev_paragraph_id = paragraph_id
        groups.setdefault((paragraph, line_num), []).append(word)
    return tuple(
        OcrLine(
            paragraph,
            tuple(sorted(words, key=lambda w: (w.box.left, w.text))),
        )
        for (paragraph, _), words in groups.items()
    )


def shape_warning(
    sizes: Sequence[tuple[float, float]], pages_per_scan: int
) -> str | None:
    """A warning when the PDF pages' shape disagrees with pages_per_scan:
    landscape pages (wider than tall) suggest 2 book pages per scan,
    portrait ones suggest 1. None when every page agrees."""
    if pages_per_scan == 1:
        odd, shape, guess = [s for s in sizes if s[0] > s[1]], "landscape", 2
    else:
        odd, shape, guess = [s for s in sizes if s[0] <= s[1]], "portrait", 1
    if not odd:
        return None
    return (
        f"{len(odd)} of {len(sizes)} PDF pages are {shape}, but pages_per_scan"
        f" = {pages_per_scan}; if each scan holds {guess} book page"
        f"{'s' if guess == 2 else ''}, set pages_per_scan = {guess}"
    )


def process_page(config: PipelineConfig, p: int) -> SpreadResult:
    """Render PDF page p and OCR it: whole as `left` (right empty) with
    pages_per_scan = 1, else its left and right halves."""
    try:
        work = config.temp_work_dir
        prefix = work / f"page_{p:03d}"
        full = work / f"page_{p:03d}.png"
        left = work / f"page_{p:03d}_L.png"
        right = work / f"page_{p:03d}_R.png"
        render = [
            PDFTOPPM,
            "-f",
            str(p),
            "-l",
            str(p),
            "-r",
            str(config.dpi),
            "-png",
            "-singlefile",
        ]
        _pdf_to_image([*render, config.pdf, prefix], full)
        if config.pages_per_scan == 1:
            lines = ocr_tsv(full, config.lang, config.psm)
            with contextlib.suppress(OSError):
                full.unlink()
            return SpreadResult(page=p, left=lines, status=SpreadStatus.SUCCESS)
        w, h = page_size(full)
        half = w // 2
        # pdftoppm -x/-y/-W/-H crop from the TOP-LEFT of the rendered page, so
        # these strips are exact halves. (sips crops from the image CENTER — a
        # subtle trap; each "half" ends up containing parts of both book pages.)
        _pdf_to_image(
            [
                *render,
                "-x",
                "0",
                "-y",
                "0",
                "-W",
                str(half),
                "-H",
                str(h),
                config.pdf,
                work / f"page_{p:03d}_L",
            ],
            left,
        )
        _pdf_to_image(
            [
                *render,
                "-x",
                str(half),
                "-y",
                "0",
                "-W",
                str(w - half),
                "-H",
                str(h),
                config.pdf,
                work / f"page_{p:03d}_R",
            ],
            right,
        )

        lines_l = ocr_tsv(left, config.lang, config.psm)
        lines_r = ocr_tsv(right, config.lang, config.psm)
        for path in (full, left, right):
            with contextlib.suppress(OSError):
                path.unlink()
        return SpreadResult(
            page=p, left=lines_l, right=lines_r, status=SpreadStatus.SUCCESS
        )
    except subprocess.CalledProcessError as e:
        return SpreadResult(
            page=p,
            error=f"Command {e.cmd}, error {e.stderr}",
            status=SpreadStatus.ERROR,
        )
    except ToolError as e:
        return SpreadResult(page=p, error=str(e), status=SpreadStatus.ERROR)


def _pdf_to_image(cmd: Sequence[str | Path], out_path: Path) -> None:
    run(cmd, True)
    if not out_path.exists():
        raise ToolError(f"pdftoppm wrote no file at path {out_path}")
