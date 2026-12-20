#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_DIR="$ROOT_DIR/.runtime"
PIDS_DIR="$RUNTIME_DIR/pids"
LOGS_DIR="$RUNTIME_DIR/logs"
API_VENV="$ROOT_DIR/api/.venv"
UV_BIN="$ROOT_DIR/.tools-venv/bin/uv"
DOCKER_BIN="${DOCKER_BIN:-/opt/homebrew/bin/docker}"
NPM_BIN="${NPM_BIN:-/usr/local/bin/npm}"

mkdir -p "$PIDS_DIR" "$LOGS_DIR" "$RUNTIME_DIR/redis-data" "$RUNTIME_DIR/mlflow"

is_running() {
  local pid_file="$1"
  if [[ -f "$pid_file" ]]; then
    local pid
    pid="$(cat "$pid_file" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
  fi
  return 1
}

stop_pid() {
  local name="$1"
  local pid_file="$PIDS_DIR/${name}.pid"
  if is_running "$pid_file"; then
    local pid
    pid="$(cat "$pid_file")"
    echo "Stopping $name (PID $pid)..."
    kill "$pid" 2>/dev/null || true
    for _ in {1..15}; do
      if ! kill -0 "$pid" 2>/dev/null; then
        break
      fi
      sleep 0.3
    done
    kill -9 "$pid" 2>/dev/null || true
  fi
  rm -f "$pid_file"
}

wait_http() {
  local url="$1"
  local label="$2"
  local tries="${3:-45}"
  for ((i = 1; i <= tries; i++)); do
    if curl -fsS "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  echo "Timed out waiting for $label at $url" >&2
  return 1
}

spawn_detached() {
  local cwd="$1"
  local log_file="$2"
  local pid_file="$3"
  shift 3
  "$API_VENV/bin/python" - "$cwd" "$log_file" "$pid_file" "$@" <<'PY'
import os, subprocess, sys
cwd, log_file, pid_file, *cmd = sys.argv[1:]
env = os.environ.copy()
env.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
with open(log_file, "ab") as lf, open(os.devnull, "rb") as dn:
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdin=dn,
        stdout=lf,
        stderr=lf,
        env=env,
        start_new_session=True,
    )
with open(pid_file, "w", encoding="utf-8") as pf:
    pf.write(str(proc.pid))
PY
}

start_worker() {
  if is_running "$PIDS_DIR/worker.pid"; then
    echo "RQ worker already running."
  else
    echo "Starting RQ worker..."
    spawn_detached "$ROOT_DIR/api" "$LOGS_DIR/worker.log" "$PIDS_DIR/worker.pid" \
      "$API_VENV/bin/python" -m lab.worker
  fi
}

start_api() {
  if is_running "$PIDS_DIR/api.pid"; then
    echo "FastAPI control plane already running."
  else
    echo "Starting FastAPI on http://127.0.0.1:8333 ..."
    spawn_detached "$ROOT_DIR/api" "$LOGS_DIR/api.log" "$PIDS_DIR/api.pid" \
      "$API_VENV/bin/uvicorn" lab.main:app --host 127.0.0.1 --port 8333 \
      --reload --reload-dir "$ROOT_DIR/api/lab"
  fi
}

start_web() {
  if is_running "$PIDS_DIR/web.pid"; then
    echo "Next.js web UI already running."
  else
    echo "Starting Next.js UI on http://localhost:3333 ..."
    spawn_detached "$ROOT_DIR/web" "$LOGS_DIR/web.log" "$PIDS_DIR/web.pid" \
      "$ROOT_DIR/web/node_modules/.bin/next" dev -p 3333
  fi
}

cmd="${1:-status}"

case "$cmd" in
  up)
    echo "==> Launching Docker services (redis + mlflow)..."
    (cd "$ROOT_DIR" && "$DOCKER_BIN" compose up -d redis mlflow)

    start_api
    start_worker
    start_web

    echo "==> Waiting for services to become ready..."
    wait_http "http://127.0.0.1:5001/health" "MLflow" 60
    wait_http "http://127.0.0.1:8333/api/health" "FastAPI" 30
    wait_http "http://localhost:3333" "Next.js UI" 60
    sleep 1
    "$API_VENV/bin/lab" status
    ;;

  down)
    stop_pid "web"
    stop_pid "worker"
    stop_pid "api"
    (cd "$ROOT_DIR" && "$DOCKER_BIN" compose down)
    echo "All LAB services stopped."
    ;;

  restart-worker)
    stop_pid "worker"
    start_worker
    sleep 1
    ;;

  restart-api)
    stop_pid "api"
    start_api
    wait_http "http://127.0.0.1:8333/api/health" "FastAPI" 30
    ;;

  status)
    "$API_VENV/bin/lab" status
    ;;

  logs)
    tail -n 50 "$LOGS_DIR"/*.log 2>/dev/null || true
    ;;

  sync)
    (cd "$ROOT_DIR/api" && "$UV_BIN" sync --python /opt/homebrew/bin/python3.12 --extra dev)
    (cd "$ROOT_DIR/web" && "$NPM_BIN" install)
    ;;

  test)
    (cd "$ROOT_DIR/api" && "$API_VENV/bin/pytest" -q)
    ;;

  *)
    echo "Usage: $0 {up|down|status|restart-worker|restart-api|logs|sync|test}" >&2
    exit 1
    ;;
esac
