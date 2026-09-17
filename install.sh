#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if command -v python3.11 >/dev/null 2>&1; then
  PYTHON=python3.11
elif command -v python3 >/dev/null 2>&1; then
  PYTHON=python3
elif command -v python >/dev/null 2>&1; then
  PYTHON=python
else
  echo "Python 3.10+ is required." >&2
  exit 1
fi

if [[ ! -x .venv/bin/python ]]; then
  echo "Creating Whirl virtual environment..."
  "$PYTHON" -m venv .venv
fi

.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv/bin/python -m pip install -r server/requirements.txt

echo
echo "Whirl is installed in .venv."
echo "Start it with: ./start.sh"
