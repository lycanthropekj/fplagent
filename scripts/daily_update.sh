#!/usr/bin/env bash
# Daily data refresh. Run by fplagent-sync.timer.
#
# The refresh call at the end is not optional: the app caches the projection
# context in-process for speed, so syncing new data without poking it leaves
# every colleague looking at yesterday's numbers.
set -uo pipefail
cd "$(dirname "$0")/.."
PORT="${PORT:-8600}"

./scripts/backup.sh

./.venv/bin/python scripts/sync.py --history || {
  echo "sync failed" >&2; exit 1; }

# Only project gameweeks that still matter.
./.venv/bin/python scripts/project.py --gw 1 --to 38 || {
  echo "projection failed" >&2; exit 1; }

# Pull every linked manager's squad and season record straight from FPL.
./.venv/bin/python scripts/sync_managers.py || echo "manager sync had failures" >&2

curl -sf -m 30 -X POST "http://127.0.0.1:${PORT}/admin/refresh" >/dev/null \
  && echo "app cache refreshed" \
  || echo "app not running (or refresh failed) — it will rebuild on next start" >&2
