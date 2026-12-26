#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -d ".venv" ]; then
  source .venv/bin/activate
elif [ -d "venv" ]; then
  source venv/bin/activate
elif [ -d ".venv-test" ]; then
  source .venv-test/bin/activate
fi
exec python3 web_main.py "$@"
