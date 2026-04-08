#!/bin/bash
# ─────────────────────────────────────────────────────────
# start.sh — Launch AI-Researcher Web UI
# Usage: bash start.sh
#
# Prerequisites:
#   1. Docker Desktop must be running
#   2. setup.env must have your API keys filled in
# ─────────────────────────────────────────────────────────

set -e

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

# ── Check Docker is running ───────────────────────────────
if ! docker info &>/dev/null; then
    echo "ERROR: Docker Desktop is not running."
    echo "       Please open Docker Desktop and wait for it to start, then re-run."
    exit 1
fi

# ── Check setup.env ───────────────────────────────────────
if [ ! -f setup.env ]; then
    echo "ERROR: setup.env not found."
    exit 1
fi

# ── Copy keys → .env (app reads from here) ───────────────
cp setup.env .env

# ── Load config to get CATEGORY/INSTANCE_ID ──────────────
source <(grep -v '^#' setup.env | grep -v '^$')

CATEGORY="${CATEGORY:-vq}"
INSTANCE_ID="${INSTANCE_ID:-one_layer_vq}"

# ── Activate venv ─────────────────────────────────────────
if [ ! -d .venv ]; then
    echo "ERROR: .venv not found."
    echo "       Run: uv venv --python 3.11 && uv pip install -e ."
    exit 1
fi
source .venv/bin/activate

# ── Kill anything on port 7039 ────────────────────────────
if lsof -i ":7039" &>/dev/null; then
    echo "Clearing port 7039..."
    lsof -ti ":7039" | xargs kill -9 2>/dev/null || true
    sleep 1
fi

echo ""
echo "─────────────────────────────────────────────────────"
echo "  AI-Researcher — Full Docker Pipeline"
echo "  URL  : http://127.0.0.1:7039"
echo "  Mode : Docker sandbox auto-starts on first query"
echo "─────────────────────────────────────────────────────"
echo ""

CATEGORY="$CATEGORY" INSTANCE_ID="$INSTANCE_ID" python web_ai_researcher.py
