#!/usr/bin/env bash
set -euo pipefail

scripts/render-diagrams.sh --check
python=""
for exe in .venv/bin/python .venv/Scripts/python.exe; do
  if [[ -x $exe ]]; then python=$exe; break; fi
done
if [[ -n $python ]]; then
  "$python" -m unittest discover -s tests
else
  echo 'SKIPPED: Python tests need the virtual environment (see README.md).' >&2
fi
if command -v cargo >/dev/null 2>&1; then
  cargo test --locked --manifest-path supervisor/Cargo.toml
else
  echo 'SKIPPED: Supervisor tests need Cargo.' >&2
fi
