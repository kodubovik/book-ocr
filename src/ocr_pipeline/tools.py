"""External tool discovery and subprocess helpers (tesseract, poppler, sips).

Tool paths: prefers PATH lookup, falls back to Homebrew (Intel/ARM: /usr/local,
/opt/homebrew). Requires poppler (pdftoppm/pdfinfo) + tesseract.
"""
import os
import shutil
import subprocess
import sys


def tool(path, *homebrew_roots):
    p = shutil.which(path)
    if p:
        return p
    for root in ("/opt/homebrew", "/usr/local"):
        cand = os.path.join(root, "bin", path)
        if os.path.exists(cand):
            return cand
    return None


TESS = tool("tesseract")
PDFTOPPM = tool("pdftoppm")
PDFINFO = tool("pdfinfo")
SIPS = "/usr/bin/sips"


def check_tools():
    """Exit if a required external tool is missing. Called from the CLI rather
    than at import time, so modules stay importable (e.g. in tests)."""
    for name, p in (("tesseract", TESS), ("pdftoppm", PDFTOPPM), ("pdfinfo", PDFINFO)):
        if not p:
            sys.exit("missing tool: %s (brew install tesseract poppler)" % name)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write("CMD FAILED: %s\n%s\n" % (" ".join(cmd), r.stderr))
    return r


def pdf_page_count(pdf_path):
    r = run([PDFINFO, pdf_path])
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.lower().startswith("pages:"):
            return int(line.split(":")[1].strip())
    return None


def page_size(png_path):
    r = run([SIPS, "-g", "pixelWidth", "-g", "pixelHeight", png_path])
    w = h = None
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.startswith("pixelWidth"):
            w = int(line.split(":")[1].strip())
        elif line.startswith("pixelHeight"):
            h = int(line.split(":")[1].strip())
    return w, h
