#!/usr/bin/env bash
# Build the whole documentation site into site/:
#   - ProperDocs (Material) prose from docs/*.md
#   - MrDocs-generated C++ reference from src/simd_mc/**/*.hpp into docs/api
# Requires: cmake + a C++23 compiler, uv, and mrdocs on PATH (or MRDOCS=<path>).
set -euo pipefail
cd "$(dirname "$0")/.."

MRDOCS="${MRDOCS:-mrdocs}"
DB=build/compile_commands.json

if [ ! -f "$DB" ]; then
    echo "==> generating $DB"
    cmake -S . -B build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON >/dev/null
fi

if command -v "$MRDOCS" >/dev/null 2>&1; then
    echo "==> mrdocs: C++ reference -> docs/api"
    "$MRDOCS" docs/mrdocs.yml --includes="$PWD/docs/mrdocs-stubs"
else
    echo "warning: mrdocs not on PATH; the API reference page will be missing" >&2
fi

echo "==> properdocs: site -> site/"
uv run --quiet --with properdocs --with mkdocs-material properdocs build --clean
