#!/usr/bin/env bash
# Run ./check.sh on a clean Ubuntu in Docker, from the committed files only
# (a fresh clone, as GitHub would see it). Uncommitted changes are not tested.
#
# Usage: ./check-ubuntu.sh [check.sh args]      e.g. ./check-ubuntu.sh --no-smoke
#   UBUNTU=22.04 ./check-ubuntu.sh               another Ubuntu release (default 24.04)
#   PLATFORM=linux/amd64 ./check-ubuntu.sh       the CPU type of GitHub's runners
#                                                (emulated on Apple silicon: slower)
#
# The image with the system tools is built once and reused; the clone, the
# virtual environment and Python itself are made fresh on every run.
set -euo pipefail
cd "$(dirname "$0")"

ubuntu=${UBUNTU:-24.04}
platform=${PLATFORM:-}
image="ocr-pipeline-check:ubuntu-$ubuntu${platform:+-${platform//\//-}}"

if ! docker info >/dev/null 2>&1; then
    echo "Docker isn't running: start Docker Desktop and try again." >&2
    exit 1
fi
if [[ -n $(git status --porcelain --untracked-files=no) ]]; then
    echo "note: uncommitted changes are not part of this run (it tests HEAD)" >&2
fi

echo "== image $image"
# python3: check.sh's smoke run generates its test PDFs with it
docker build -q ${platform:+--platform "$platform"} -t "$image" - <<EOF >/dev/null
FROM ubuntu:$ubuntu
RUN apt-get update \\
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \\
      tesseract-ocr tesseract-ocr-eng poppler-utils git ca-certificates python3 \\
 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/
EOF

docker run --rm ${platform:+--platform "$platform"} -v "$PWD:/src:ro" "$image" bash -c '
    set -e
    git config --global --add safe.directory "*"
    git clone -q /src /work && cd /work
    echo "== $(. /etc/os-release && echo "$PRETTY_NAME"), $(uname -m)," \
         "$(tesseract --version 2>&1 | head -1), $(pdfinfo -v 2>&1 | head -1)," \
         "commit $(git rev-parse --short HEAD)"
    uv sync -q
    ./check.sh "$@"
' _ "$@"
