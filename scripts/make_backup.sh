#!/usr/bin/env bash
# Build the end-of-session backup tarball for Professor xG.
#
# The exclude list below is an ACCESS CONTROL, not housekeeping. This tarball leaves the
# machine: `.env` holds a live OpenAI API key and `data/fpl.db` holds people's password
# hashes. Getting the list right the FIRST time is the whole control — re-uploading does not
# undo a bad upload, because file shares keep old revisions.
#
# `.git` and the non-database files under data/ ARE included, matching every prior tarball.
#
#   ./scripts/make_backup.sh          -> backups/backup_2026-08-19_eod_fplagent.tar.gz
#   ./scripts/make_backup.sh pm       -> backups/backup_2026-08-19pm_eod_fplagent.tar.gz
set -euo pipefail
cd "$(dirname "$0")/.."

LABEL="${1:-}"
OUT="backups/backup_$(date +%F)${LABEL}_eod_fplagent.tar.gz"
mkdir -p backups

tar -czf "$OUT" \
  --exclude='.venv' --exclude='__pycache__' --exclude='.pytest_cache' \
  --exclude='.env' --exclude='data/fpl.db*' --exclude='data/backups' \
  --exclude='data/session_secret' --exclude='data/cache' --exclude='backups' \
  -C "$(dirname "$PWD")" "$(basename "$PWD")"

# Verify what was BUILT, never what was meant. A guard that only warns is one somebody
# uploads past, so this deletes the artifact and fails.
PROTECTED='(/\.env$|fpl\.db|/data/backups/|session_secret)'
if LEAKED=$(tar -tzf "$OUT" | grep -E "$PROTECTED" || true); [ -n "$LEAKED" ]; then
  rm -f "$OUT"
  echo "REFUSING TO BACK UP — protected paths ended up in the tarball:" >&2
  echo "$LEAKED" | sed 's/^/  /' | head -20 >&2
  echo "Artifact deleted. Fix the exclude list above before uploading anything." >&2
  exit 1
fi

chmod 600 "$OUT"
echo "$OUT  ($(du -h "$OUT" | cut -f1), $(tar -tzf "$OUT" | wc -l) entries)"
