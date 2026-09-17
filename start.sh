#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ ! -x .venv/bin/python ]]; then
  echo ".venv is missing; running installer first..."
  "$ROOT/install.sh"
fi

PORT="${WHIRL_PORT:-8080}"
MODELS_DIR="${WHIRL_MODELS_DIR:-models}"

echo "Starting Whirl..."
echo "Local URL: http://localhost:${PORT}"
echo "Models: ${MODELS_DIR}"
echo "Press Ctrl+C to stop."
echo

exec .venv/bin/python -m server.main
