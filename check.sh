#!/usr/bin/env bash
# Pre-review gate: lint, types, tests, a smoke run with the real tools, and
# the sample book scored against its gold.
# Runs every step, prints a summary, exits non-zero if any step failed.
# Usage: ./check.sh            (all steps)
#        ./check.sh --no-smoke (skip the real-tool runs)
#        ./check.sh --real-only (only the real-tool runs; CI runs the rest as
#                                separate steps)
set -uo pipefail
cd "$(dirname "$0")"

failed=()
step() {
    local name=$1
    shift
    echo "== $name"
    if "$@"; then
        echo "   ok"
    else
        echo "   FAILED"
        failed+=("$name")
    fi
}

mode=${1:-}
case $mode in
"" | --no-smoke | --real-only) ;;
*) echo "unknown option: $mode (use --no-smoke or --real-only)" >&2; exit 2 ;;
esac

if [[ $mode != "--real-only" ]]; then
    step "ruff check" uv run ruff check
    step "ruff format" uv run ruff format --check
    step "mypy" uv run mypy
    step "pytest" uv run pytest -q
fi

smoke() {
    local tmp
    tmp=$(mktemp -d)
    # A 2-page landscape PDF: one line of text on each half, and on each
    # half a running head + page number of the sample book (config/example.toml).
    # With a 2nd argument "portrait": a 2-page portrait PDF, one book page each.
    local gen
    gen=$(cat <<'EOF'
import sys

portrait = sys.argv[2:] == ["portrait"]

objs = ["<< /Type /Catalog /Pages 2 0 R >>", None,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
kids = []
for n in (1, 2):
    if portrait:
        box = "600 800"
        content = (f"BT /F1 24 Tf 60 720 Td (MY BOOK TITLE {n}) Tj ET "
                   f"BT /F1 24 Tf 60 400 Td (Single page {n} text) Tj ET")
    else:
        box = "800 600"
        content = (f"BT /F1 24 Tf 60 520 Td (MY BOOK TITLE {2 * n}) Tj ET "
                   f"BT /F1 24 Tf 460 520 Td (CHAPTER ONE, THE START {2 * n + 1}) Tj ET "
                   f"BT /F1 24 Tf 60 300 Td (Left page {n} text) Tj ET "
                   f"BT /F1 24 Tf 460 300 Td (Right page {n} text) Tj ET")
    objs.append(f"<< /Length {len(content)} >>\nstream\n{content}\nendstream")
    objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {box}] "
                f"/Contents {len(objs)} 0 R /Resources << /Font << /F1 3 0 R >> >> >>")
    kids.append(len(objs))
objs[1] = f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>"
out, offsets = b"%PDF-1.4\n", []
for i, o in enumerate(objs, 1):
    offsets.append(len(out))
    out += f"{i} 0 obj\n{o}\nendobj\n".encode()
xref = len(out)
out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
open(sys.argv[1], "wb").write(out)
EOF
)
    python3 -c "$gen" "$tmp/two.pdf"
    python3 -c "$gen" "$tmp/one.pdf" portrait
    local ok=0 out
    # 1. Happy path: both spreads OCR'd, no failures; the sample book's
    #    running heads are removed by its config, and recorded as such.
    out=$(uv run ocr-pipeline run "$tmp/two.pdf" "$tmp/ok" "$tmp/w1" --dpi 100 --psm 6 \
        --book config/example.toml 2>&1)
    if [[ $out != *"done pages 1..2 of 2 ->"* ]] || [[ $(grep -c "Right page" "$tmp/ok.md") -ne 2 ]] \
        || [[ $out == *"warning:"* ]]; then
        echo "   happy path: unexpected result"; echo "$out" | tail -5; ok=1
    fi
    if grep -q "MY BOOK TITLE\|CHAPTER ONE" "$tmp/ok.md" \
        || [[ $(grep -c '"running_head_with_page"' "$tmp/ok.removed.json") -ne 4 ]]; then
        echo "   book config: expected 4 running heads removed"; grep -n "TITLE\|CHAPTER" "$tmp/ok.md"; ok=1
    fi
    # 1b. Without the book file the default has no running heads: they stay.
    #     The default is 1 page per scan, so the landscape pages get a warning.
    out=$(uv run ocr-pipeline run "$tmp/two.pdf" "$tmp/nobook" "$tmp/w4" --dpi 100 --psm 6 2>&1)
    if [[ $(grep -c "MY BOOK TITLE" "$tmp/nobook.md") -ne 2 ]]; then
        echo "   default config: expected the 2 'MY BOOK TITLE' heads kept"; ok=1
    fi
    if [[ $out != *"warning: 2 of 2 PDF pages are landscape"* ]]; then
        echo "   shape warning: expected one for landscape pages"; echo "$out" | tail -5; ok=1
    fi
    # 1c. One book page per scan: a portrait PDF, OCR'd whole, no warning;
    #     each page is still a "## Spread N" section, the book's heads removed.
    out=$(uv run ocr-pipeline run "$tmp/one.pdf" "$tmp/single" "$tmp/w5" --dpi 100 --psm 6 \
        --book config/example.toml --pages-per-scan 1 2>&1)
    if [[ $out == *"warning:"* ]] || [[ $(grep -c "Single page" "$tmp/single.md") -ne 2 ]] \
        || [[ $(grep -c "^## Spread" "$tmp/single.md") -ne 2 ]] || grep -q "MY BOOK TITLE" "$tmp/single.md"; then
        echo "   one page per scan: unexpected result"; echo "$out" | tail -5; cat "$tmp/single.md"; ok=1
    fi
    # 2. OCR failure: every spread fails, the run still completes.
    out=$(uv run ocr-pipeline run "$tmp/two.pdf" "$tmp/bad" "$tmp/w2" --dpi 100 --lang zzz 2>&1)
    if [[ $out != *"(2 failed"* ]]; then
        echo "   tesseract failure: expected '2 failed'"; echo "$out" | tail -5; ok=1
    fi
    # 3. Render failure: a page past the end fails alone.
    out=$(uv run ocr-pipeline run "$tmp/two.pdf" "$tmp/past" "$tmp/w3" --dpi 100 --total-pages 3 2>&1)
    if [[ $out != *"(1 failed"* ]]; then
        echo "   render failure: expected '1 failed'"; echo "$out" | tail -5; ok=1
    fi
    rm -rf "$tmp"
    return $ok
}

# The public-domain sample book (samples/sp-4004): a real scan, scored
# against its gold. Margins, not exact numbers: another tesseract version may
# move a character or two. Published: CER 0.7%, recall and precision 100%.
sample() {
    local tmp out total
    tmp=$(mktemp -d)
    uv run ocr-pipeline run --book samples/sp-4004/book.toml "$tmp/sample" "$tmp/work" \
        >/dev/null 2>&1 || { echo "   sample run failed"; rm -rf "$tmp"; return 1; }
    out=$(uv run ocr-pipeline eval "$tmp/sample.md" --book samples/sp-4004/book.toml 2>&1)
    rm -rf "$tmp"
    total=$(echo "$out" | awk '$1 == "total"')
    # columns: total CER WER removed wrong missed prec recall
    if ! echo "$total" | awk '{gsub("%", ""); exit !($2 < 1.5 && $7 == 100 && $8 == 100)}'; then
        echo "   expected CER < 1.5%, precision and recall 100%"; echo "$out"; return 1
    fi
    echo "   $(echo "$total" | awk '{print "CER " $2 ", WER " $3 ", precision " $7 ", recall " $8}')"
}

if [[ $mode != "--no-smoke" ]]; then
    step "smoke run (real tools)" smoke
    step "sample book (real scan vs gold)" sample
fi

echo
if ((${#failed[@]})); then
    echo "FAILED: ${failed[*]}"
    exit 1
fi
echo "all checks passed"
