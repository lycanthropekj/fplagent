#!/usr/bin/env python3
"""Pull squad + season stats for every user who has linked a manager id.

Run nightly by fplagent-sync.timer. One unreachable or too-early manager id must
never stop the rest of the office being updated, so failures are collected and
reported rather than raised.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import db, manager_sync
from app.main import save_squad


def main() -> int:
    db.init()
    with db.session() as conn:
        results = manager_sync.sync_all(conn, save_squad=save_squad)
    if not results:
        print("no users have linked a manager id yet")
        return 0
    failed = 0
    for r in results:
        if r.get("ok"):
            print(f"  {r.get('user','?'):<20s} {r.get('team_name') or '—':<24s} "
                  f"{r.get('history_gws',0)} GWs | {r.get('squad','')}")
        else:
            failed += 1
            print(f"  ! {r.get('user') or r.get('user_id')}: "
                  f"{r.get('error') or r.get('reason')}", file=sys.stderr)
    print(f"{len(results)-failed}/{len(results)} managers synced")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
