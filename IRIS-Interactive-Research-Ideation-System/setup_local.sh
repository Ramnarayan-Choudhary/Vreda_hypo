#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if command -v python3.12 >/dev/null 2>&1; then
  PYTHON_BIN="python3.12"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
else
  echo "Python 3.12 is required but was not found."
  exit 1
fi

PYTHON_VERSION="$($PYTHON_BIN -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [[ "$PYTHON_VERSION" != "3.12" ]]; then
  echo "This project currently supports Python 3.12. Found $PYTHON_VERSION."
  exit 1
fi

cd "$ROOT_DIR"
"$PYTHON_BIN" -m venv --clear .venv
source .venv/bin/activate

ACTIVE_VERSION="$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [[ "$ACTIVE_VERSION" != "3.12" ]]; then
  echo "Virtual environment creation failed. Expected Python 3.12, got $ACTIVE_VERSION."
  exit 1
fi

python -m pip install setuptools wheel
python -m pip install --no-build-isolation -r requirements.txt

cat <<'EOF'

Setup complete.

Next:
1. source .venv/bin/activate
2. export GEMINI_API_KEY="your_key_here"
3. python app.py

Semantic Scholar is optional. Leave SEMANTIC_SCHOLAR_API_KEY unset if you do not need it.
EOF
