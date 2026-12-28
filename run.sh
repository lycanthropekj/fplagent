#!/usr/bin/env bash
# Start Professor xG on the office network.
#   ./run.sh            -> LAN, port 8600
#   PORT=9000 ./run.sh  -> different port
set -euo pipefail
cd "$(dirname "$0")"
PORT="${PORT:-8600}"
HOST="${HOST:-0.0.0.0}"
./.venv/bin/python scripts/sync.py
./.venv/bin/python scripts/project.py --gw 1 --to 38 >/dev/null
echo "Professor xG -> http://$(hostname -I | awk '{print $1}'):${PORT}"
exec ./.venv/bin/python -m uvicorn app.main:app --host "$HOST" --port "$PORT"
