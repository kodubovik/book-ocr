"""External tool discovery and subprocess helpers (tesseract, poppler).

Tool paths: prefers PATH lookup, falls back to Homebrew (Intel/ARM: /usr/local,
/opt/homebrew). Requires poppler (pdftoppm/pdfinfo) + tesseract.
"""

import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path


class ToolError(Exception):
    """A tool returned an error."""


def tool(name: str) -> str:
    """Absolute path of an executable, or the bare name if it can't be found.

    A missing tool is reported by check_tools(), not here, so importing this
    module never fails.
    """
    found = shutil.which(name)
    if found:
        return found
    for root in ("/opt/homebrew", "/usr/local"):
        cand = os.path.join(root, "bin", name)
        if os.path.exists(cand):
            return cand
    return name


TESS = tool("tesseract")
PDFTOPPM = tool("pdftoppm")
PDFINFO = tool("pdfinfo")


def check_tools() -> None:
    """Exit if a required external tool is missing. Called from the CLI rather
    than at import time, so modules stay importable (e.g. in tests)."""
    for exe in (TESS, PDFTOPPM, PDFINFO):
        if shutil.which(exe) is None:
            sys.exit(f"missing tool: {exe} (brew install tesseract poppler)")


def run(
    cmd: Sequence[str | Path], check: bool = False
) -> subprocess.CompletedProcess[str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, check=check)
    except subprocess.CalledProcessError as e:
        _print_stderr(cmd, e.stderr)
        raise
    if r.returncode != 0:
        _print_stderr(cmd, r.stderr)
    return r


def _print_stderr(cmd: Sequence[str | Path], error: str) -> None:
    joined = " ".join(str(c) for c in cmd)
    sys.stderr.write(f"CMD FAILED: {joined}\n{error}\n")


def pdf_page_count(pdf_path: Path) -> int:
    r = run([PDFINFO, pdf_path], True)
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.lower().startswith("pages:"):
            return int(line.split(":")[1].strip())
    raise ToolError(f"Could not determine page count from pdfinfo for {pdf_path}")


def pdf_page_sizes(pdf_path: Path, first: int, last: int) -> list[tuple[float, float]]:
    """(width, height) in points of PDF pages first..last, as displayed
    (a page rotated by 90 or 270 degrees has its sides swapped)."""
    r = run([PDFINFO, "-f", str(first), "-l", str(last), pdf_path], True)
    sizes: dict[int, tuple[float, float]] = {}
    rotated: set[int] = set()
    for line in r.stdout.splitlines():
        words = line.split()
        if len(words) < 4 or words[0] != "Page" or not words[1].isdigit():
            continue
        page = int(words[1])
        if words[2] == "size:":
            sizes[page] = (float(words[3]), float(words[5]))
        elif words[2] == "rot:" and int(words[3]) % 180 == 90:
            rotated.add(page)
    return [
        (h, w) if page in rotated else (w, h) for page, (w, h) in sorted(sizes.items())
    ]


def page_size(png_path: Path) -> tuple[int, int]:
    """Pixel (width, height) of a PNG, read from its header: the IHDR chunk
    always comes first, with width and height as big-endian 32-bit integers.
    No external tool, so it works the same on macOS and Linux."""
    try:
        with png_path.open("rb") as f:
            head = f.read(24)
    except OSError as e:
        raise ToolError(f"{png_path} can not get image width and height") from e
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        raise ToolError(f"{png_path} can not get image width and height")
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")
