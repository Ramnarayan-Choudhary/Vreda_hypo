#!/bin/bash
# ─────────────────────────────────────────────────────────
# start_sandbox.sh — Run the local code-execution sandbox
# This replaces the Docker container for local development.
# Run this in a SEPARATE terminal before start.sh
# ─────────────────────────────────────────────────────────

set -e

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

# Activate venv
source .venv/bin/activate

# Load env
if [ -f setup.env ]; then
    export $(grep -v '^#' setup.env | grep -v '^$' | xargs)
fi

PORT=${PORT:-8000}
WORKPLACE=${DOCKER_WORKPLACE_NAME:-workplace_local}

# Create workplace if it doesn't exist
mkdir -p "$WORKPLACE"

echo "─────────────────────────────────────────────────────"
echo "  AI-Researcher Local Sandbox"
echo "  Workplace : $REPO_DIR/$WORKPLACE"
echo "  Port      : $PORT"
echo "─────────────────────────────────────────────────────"
echo ""
echo "  Keep this terminal open while running experiments."
echo "  Press Ctrl+C to stop."
echo ""

python docker/tcp_server.py --port "$PORT" --workplace "$REPO_DIR/$WORKPLACE"
