#!/usr/bin/env bash
# Start the ModelView Studio backend and frontend together.
# Press Ctrl+C to stop both processes.

set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR" || exit 1

HOST="127.0.0.1"
BACKEND_PORT="8000"
FRONTEND_PORT="${MODELVIEW_FRONTEND_PORT:-5173}"
ORIGINAL_FRONTEND_PORT="$FRONTEND_PORT"
PYTHON="$ROOT_DIR/.venv/bin/python"
VITE="$ROOT_DIR/frontend/node_modules/.bin/vite"

BACKEND_PID=""
FRONTEND_PID=""
CLEANED_UP=0

cleanup() {
  local exit_code=$?
  if [[ "$CLEANED_UP" -eq 1 ]]; then
    return
  fi
  CLEANED_UP=1
  trap - EXIT INT TERM

  if [[ -n "$FRONTEND_PID" || -n "$BACKEND_PID" ]]; then
    echo
    echo "[ModelView] 正在停止前后端…"
    local pid
    for pid in "$FRONTEND_PID" "$BACKEND_PID"; do
      if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        kill -TERM "$pid" 2>/dev/null || true
      fi
    done
    sleep 0.4
    for pid in "$FRONTEND_PID" "$BACKEND_PID"; do
      if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        kill -KILL "$pid" 2>/dev/null || true
      fi
    done
    wait 2>/dev/null || true
    echo "[ModelView] 已停止。"
  fi
  exit "$exit_code"
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

fail() {
  echo "[ModelView] $1" >&2
  exit 1
}

if [[ ! -x "$PYTHON" ]]; then
  fail "找不到 .venv/bin/python，请先在仓库根目录执行：uv sync"
fi
if [[ ! -x "$VITE" ]]; then
  fail "找不到 frontend/node_modules/.bin/vite，请先执行：cd frontend && pnpm install --frozen-lockfile"
fi
if ! command -v node >/dev/null 2>&1; then
  fail "找不到 node，请先安装 Node.js ≥ 22.12"
fi

port_is_available() {
  "$PYTHON" - "$1" <<'PY'
import socket
import sys

sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    sock.bind(("127.0.0.1", int(sys.argv[1])))
except OSError:
    sys.exit(1)
finally:
    sock.close()
PY
}

if ! port_is_available "$BACKEND_PORT"; then
  fail "端口 ${BACKEND_PORT}（后端）已被占用，请先停止占用进程。"
fi
if ! port_is_available "$FRONTEND_PORT"; then
  if [[ -n "${MODELVIEW_FRONTEND_PORT:-}" ]]; then
    fail "MODELVIEW_FRONTEND_PORT=${FRONTEND_PORT} 已被占用，请换一个端口。"
  fi
  for candidate in 5174 5175 5176 5177 5178 5179 5180; do
    if port_is_available "$candidate"; then
      FRONTEND_PORT="$candidate"
      break
    fi
  done
  if [[ "$FRONTEND_PORT" == "$ORIGINAL_FRONTEND_PORT" ]]; then
    fail "端口 ${ORIGINAL_FRONTEND_PORT} 已被占用，且 5174–5180 也没有可用端口。"
  fi
  echo "[ModelView] 端口 ${ORIGINAL_FRONTEND_PORT} 已被占用，前端改用 ${FRONTEND_PORT}。"
fi
FRONTEND_URL="http://${HOST}:${FRONTEND_PORT}"
BACKEND_URL="http://${HOST}:${BACKEND_PORT}"

wait_for_url() {
  local url="$1"
  local attempt
  for attempt in $(seq 1 120); do
    if command -v curl >/dev/null 2>&1; then
      if curl -fsS --max-time 1 "$url" >/dev/null 2>&1; then
        return 0
      fi
    elif "$PYTHON" -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=1)' "$url" >/dev/null 2>&1; then
      return 0
    fi
    if ! kill -0 "$BACKEND_PID" 2>/dev/null || ! kill -0 "$FRONTEND_PID" 2>/dev/null; then
      return 1
    fi
    sleep 0.25
  done
  return 1
}

echo "============================================================"
echo "  ModelView Studio · 开发环境"
echo "------------------------------------------------------------"
echo "  打开页面：${FRONTEND_URL}/library"
echo "  后端健康：${BACKEND_URL}/api/health"
echo "  API 文档：${BACKEND_URL}/docs"
echo "  数据目录：${MODELVIEW_DATA_DIR:-${ROOT_DIR}/backend/data}"
echo "  按 Ctrl+C 同时停止前后端"
echo "============================================================"

echo "[ModelView] 正在启动后端与前端…"
PYTHONUNBUFFERED=1 "$PYTHON" -m uvicorn backend.main:app --host "$HOST" --port "$BACKEND_PORT" &
BACKEND_PID=$!
(
  cd "$ROOT_DIR/frontend" || exit 1
  exec "$VITE" --host "$HOST" --port "$FRONTEND_PORT" --strictPort
) &
FRONTEND_PID=$!

echo "[ModelView] 后端 PID：${BACKEND_PID} · 前端 PID：${FRONTEND_PID}"

if ! wait_for_url "${BACKEND_URL}/api/health"; then
  fail "后端未能在 ${BACKEND_URL} 就绪；请查看上方日志。"
fi
echo "[ModelView] ✓ 后端已就绪：${BACKEND_URL}/api/health"

if ! wait_for_url "${FRONTEND_URL}/library"; then
  fail "前端未能在 ${FRONTEND_URL} 就绪；请查看上方日志。"
fi
echo "[ModelView] ✓ 前端已就绪：${FRONTEND_URL}/library"
echo "[ModelView] 启动完成。按 Ctrl+C 停止前后端。"

# Wait until either child exits or Ctrl+C interrupts this loop.
while kill -0 "$BACKEND_PID" 2>/dev/null && kill -0 "$FRONTEND_PID" 2>/dev/null; do
  sleep 0.5
done

if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
  wait "$BACKEND_PID" 2>/dev/null
  echo "[ModelView] 后端已退出，正在停止前端…"
else
  wait "$FRONTEND_PID" 2>/dev/null
  echo "[ModelView] 前端已退出，正在停止后端…"
fi
exit 1
