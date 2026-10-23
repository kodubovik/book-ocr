"""External tool discovery and subprocess helpers (tesseract, poppler, sips).

Tool paths: prefers PATH lookup, falls back to Homebrew (Intel/ARM: /usr/local,
/opt/homebrew). Requires poppler (pdftoppm/pdfinfo) + tesseract.
"""

import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path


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
SIPS = "/usr/bin/sips"


def check_tools() -> None:
    """Exit if a required external tool is missing. Called from the CLI rather
    than at import time, so modules stay importable (e.g. in tests)."""
    for exe in (TESS, PDFTOPPM, PDFINFO):
        if shutil.which(exe) is None:
            sys.exit(f"missing tool: {exe} (brew install tesseract poppler)")


def run(cmd: Sequence[str | Path], check: bool = False) -> subprocess.CompletedProcess[str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, check=check)
        """Fallback logic to capture stderr when check=False"""
        if r.returncode != 0 and not check:
            _print_stderr(cmd, r.stderr)
    except subprocess.CalledProcessError as e:
        _print_stderr(cmd, e.stderr)
        raise
    return r

def _print_stderr(cmd: Sequence[str | Path], error) -> None:
    joined = " ".join(str(c) for c in cmd)
    sys.stderr.write(f"CMD FAILED: {joined}\n{error}\n")


def pdf_page_count(pdf_path: Path) -> int | None:
    r = run([PDFINFO, pdf_path])
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.lower().startswith("pages:"):
            return int(line.split(":")[1].strip())
    return None


def page_size(png_path: Path) -> tuple[int, int]:
    """Pixel (width, height) of an image, or None if sips can't read it."""
    r = run([SIPS, "-g", "pixelWidth", "-g", "pixelHeight", png_path])
    if r.returncode != 0:
        raise ToolError(f"{png_path} can not get image width and height")
    w = h = None
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.startswith("pixelWidth"):
            w = int(line.split(":")[1].strip())
        elif line.startswith("pixelHeight"):
            h = int(line.split(":")[1].strip())
    if w is None or h is None:
        raise ToolError(f"{png_path} can not get image width and height")
    return w, h

class ToolError(Exception):
    """A tool returned an error."""