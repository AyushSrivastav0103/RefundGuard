#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")"/.. >/dev/null 2>&1 && pwd)"
cd "$REPO_ROOT"

# Load simple .env (strip quotes)
if [ -f ".env" ]; then
  echo "[run_server] loading .env"
  # read and export KEY=VAL pairs ignoring comments and empty lines
  while IFS= read -r line || [ -n "$line" ]; do
    # skip empty or comment lines
    [[ -z "$line" ]] && continue
    [[ "$line" =~ ^\s*# ]] && continue
    if [[ "$line" =~ ^\s*([^=]+)=(.*)$ ]]; then
      k="${BASH_REMATCH[1]}"
      v="${BASH_REMATCH[2]}"
      # remove surrounding quotes if present
      v="${v%\"}"
      v="${v#\"}"
      export "$k"="$v"
    fi
  done < .env
fi

# virtualenv activation
if [ -f ".venv/bin/activate" ]; then
  echo "[run_server] activating .venv"
  # shellcheck disable=SC1091
  source .venv/bin/activate
else
  echo "[run_server] .venv not found, continuing with system python"
fi

# ensure uvicorn exists
if ! command -v uvicorn >/dev/null 2>&1; then
  echo "[run_server] uvicorn not found, installing quickly..."
  python -m pip install --upgrade pip
  python -m pip install "uvicorn[standard]"
fi

echo "[run_server] starting uvicorn (0.0.0.0:8000)"
uvicorn refund_guard_mcp_server:app --reload --host 0.0.0.0 --port 8000
