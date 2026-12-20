#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

echo "========================================================"
echo " ForgeLM — Open-Source AI Model Foundry Installer"
echo " Platform: ${OS_NAME} (${ARCH_NAME})"
echo "========================================================"

# 1. Locate Python 3.12 (preferred) or Python 3.11+
PY_BIN=""
for cand in python3.12 /opt/homebrew/bin/python3.12 /usr/local/bin/python3.12 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    PY_BIN="$(command -v "$cand")"
    break
  fi
done

if [[ -z "$PY_BIN" ]]; then
  echo "Error: Python 3.12+ is required. Install via 'brew install python@3.12'." >&2
  exit 1
fi
echo "==> Using Python: $PY_BIN ($("$PY_BIN" --version))"

# 2. Locate or bootstrap `uv`
if command -v uv >/dev/null 2>&1; then
  UV_BIN="$(command -v uv)"
elif [[ -x "$ROOT_DIR/.tools-venv/bin/uv" ]]; then
  UV_BIN="$ROOT_DIR/.tools-venv/bin/uv"
else
  echo "==> Bootstrapping uv package manager into .tools-venv ..."
  "$PY_BIN" -m venv "$ROOT_DIR/.tools-venv"
  "$ROOT_DIR/.tools-venv/bin/pip" install --quiet --upgrade pip uv
  UV_BIN="$ROOT_DIR/.tools-venv/bin/uv"
fi
echo "==> Using uv: $UV_BIN"

# 3. Install Control-Plane API & CLI (`api/.venv`)
echo "==> Syncing ForgeLM Control-Plane API & CLI (api/.venv)..."
(cd "$ROOT_DIR/api" && "$UV_BIN" sync --python "$PY_BIN" --extra dev)

# 4. Install isolated training, evaluation, surgery & cloud GPU engine environments
ENGINES=("litgpt" "eval" "surgery" "cloud")
if [[ "$OS_NAME" == "Darwin" && "$ARCH_NAME" == "arm64" ]]; then
  ENGINES=("mlx" "${ENGINES[@]}")
fi

for eng in "${ENGINES[@]}"; do
  if [[ -f "$ROOT_DIR/engines/$eng/pyproject.toml" ]]; then
    if [[ "$OS_NAME" != "Darwin" && "$eng" == "eval" ]]; then
      echo "==> Note: engines/eval includes mlx-lm on Apple Silicon; syncing compatible deps..."
    fi
    echo "==> Syncing isolated engine: engines/$eng/.venv ..."
    (cd "$ROOT_DIR/engines/$eng" && "$UV_BIN" sync --python "$PY_BIN") || echo "    [warn] Optional engine '$eng' skipped on this platform."
  fi
done

# 5. Install Next.js Web Studio (`web/node_modules`)
if command -v npm >/dev/null 2>&1; then
  echo "==> Installing Next.js Web Studio dependencies (web/)..."
  (cd "$ROOT_DIR/web" && npm install)
else
  echo "Warning: npm not found. Install Node.js 20+ to run the Web UI on :3333." >&2
fi

# 6. Initialize .env from .env.example if not present
if [[ ! -f "$ROOT_DIR/.env" && -f "$ROOT_DIR/.env.example" ]]; then
  cp "$ROOT_DIR/.env.example" "$ROOT_DIR/.env"
  echo "==> Created .env from .env.example (secrets also resolve from macOS Keychain)."
fi

chmod +x "$ROOT_DIR/forgelm" "$ROOT_DIR/lab" "$ROOT_DIR/scripts/lab-ctl.sh"

echo ""
echo "========================================================"
echo " ForgeLM installation complete!"
echo " Start everything:   ./forgelm up      (or: make up)"
echo " Open Web Foundry:   http://localhost:3333"
echo " Check health:       ./forgelm status"
echo "========================================================"
