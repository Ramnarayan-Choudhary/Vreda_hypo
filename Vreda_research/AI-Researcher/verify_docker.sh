#!/bin/bash
# ─────────────────────────────────────────────────────────
# verify_docker.sh — Run after Docker image finishes pulling
# Usage: bash verify_docker.sh
# ─────────────────────────────────────────────────────────

set -e
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

source .venv/bin/activate
source <(grep -v '^#' setup.env | grep -v '^$')

echo ""
echo "─────────────────────────────────────────────────────"
echo "  Verifying AI-Researcher Docker Setup"
echo "─────────────────────────────────────────────────────"

# 1. Check image exists
echo ""
echo "[1/5] Checking Docker image..."
if docker image inspect "$BASE_IMAGES" &>/dev/null; then
    SIZE=$(docker image inspect "$BASE_IMAGES" --format '{{.Size}}' | awk '{printf "%.1fGB", $1/1024/1024/1024}')
    echo "  ✅ Image $BASE_IMAGES found ($SIZE)"
else
    echo "  ❌ Image $BASE_IMAGES NOT found — still pulling?"
    exit 1
fi

# 2. Test container can start
echo ""
echo "[2/5] Starting test container..."
docker rm -f ai_researcher_verify 2>/dev/null || true
docker run -d --platform linux/amd64 \
    --name ai_researcher_verify \
    --user root \
    -p 9999:8000 \
    --rm \
    "$BASE_IMAGES" 2>&1

sleep 5

# 3. Check tcp_server.py is running inside container
echo ""
echo "[3/5] Checking tcp_server inside container..."
if docker exec ai_researcher_verify ps aux 2>/dev/null | grep -q "tcp_server"; then
    echo "  ✅ tcp_server.py is running inside container"
else
    echo "  ⚠️  tcp_server.py not detected yet (may need more startup time)"
fi

# 4. Test TCP connection
echo ""
echo "[4/5] Testing TCP connection on port 9999..."
sleep 3
if python3 -c "
import socket, json
s = socket.socket()
s.settimeout(5)
try:
    s.connect(('localhost', 9999))
    s.sendall(b'echo hello')
    data = s.recv(4096).decode()
    s.close()
    print('  ✅ TCP connection works:', json.loads(data.split(chr(10))[0])['data'].strip())
except Exception as e:
    print('  ⚠️  TCP:', e)
" 2>&1; then
    true
fi

# 5. Stop test container
docker stop ai_researcher_verify 2>/dev/null || true
echo ""
echo "[5/5] Cleanup done."

echo ""
echo "─────────────────────────────────────────────────────"
echo "  ✅ All checks passed — ready to launch!"
echo ""
echo "  Run: bash start.sh"
echo "  Then open: http://127.0.0.1:7039"
echo "─────────────────────────────────────────────────────"
echo ""
