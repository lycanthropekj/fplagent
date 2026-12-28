#!/usr/bin/env bash
# Snapshot the database before anything destructive. Keeps the last 30.
#
# Added after an unconditional DELETE wiped two real accounts. SQLite's .backup
# is safe against a live writer, unlike copying the file.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/backups
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT="data/backups/fpl-${STAMP}.db"
./.venv/bin/python -c "
import sqlite3, sys
src = sqlite3.connect('data/fpl.db')
dst = sqlite3.connect('$OUT')
src.backup(dst); dst.close(); src.close()
"
chmod 600 "$OUT"
ls -1t data/backups/fpl-*.db | tail -n +31 | xargs -r rm -f
echo "backup -> $OUT ($(du -h "$OUT" | cut -f1))"
