#!/bin/sh
# Render architecture diagrams, or with --check verify they are current.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
command=render
[ "${1:-}" = "--check" ] && command=check
exec "${PYTHON:-python3}" "$root/scripts/architecture/diagrams.py" "$command" \
  --architecture "$root/docs/architecture" --package "miax=$root/src/miax"
