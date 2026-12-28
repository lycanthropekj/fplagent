#!/usr/bin/env python3
"""Compute and store expected points for a range of gameweeks.

  python scripts/project.py                 # next GW
  python scripts/project.py --gw 1 --to 6   # a horizon
  python scripts/project.py --show 25       # print the top N
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import db, projections as pj


def next_gw(conn) -> int:
    r = conn.execute("SELECT id FROM gameweek WHERE is_next=1 ORDER BY id LIMIT 1").fetchone()
    if r:
        return r["id"]
    r = conn.execute("SELECT MIN(id) AS id FROM gameweek WHERE finished=0").fetchone()
    return r["id"] if r and r["id"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gw", type=int, default=None)
    ap.add_argument("--to", type=int, default=None)
    ap.add_argument("--show", type=int, default=0)
    args = ap.parse_args()

    with db.session() as conn:
        start = args.gw or next_gw(conn)
        end = args.to or start
        print(f"building context (model {pj.MODEL_VERSION})...")
        ctx = pj.build_context(conn)

        for gw in range(start, end + 1):
            proj = pj.project_gw(ctx, gw)
            n = pj.store_projections(conn, gw, proj)
            played = sum(1 for v in proj.values() if v["n_fixtures"] > 0)
            blanks = sum(1 for v in proj.values() if v["n_fixtures"] == 0)
            dbl = sum(1 for v in proj.values() if v["n_fixtures"] > 1)
            print(f"  GW{gw}: {n} players stored | {played} with fixtures, "
                  f"{blanks} blank, {dbl} double")

        if args.show:
            names = {r["id"]: (r["web_name"], r["position"], r["now_cost"], r["team_id"])
                     for r in conn.execute("SELECT * FROM player")}
            teams = {r["id"]: r["short_name"] for r in conn.execute("SELECT * FROM team")}
            proj = pj.project_gw(ctx, start)
            top = sorted(proj.items(), key=lambda kv: -kv[1]["xpts"])[:args.show]
            print(f"\n  top {args.show} for GW{start}:")
            print(f"  {'player':16s} {'pos':4s} {'team':5s} {'£':>5s} {'xPts':>5s} "
                  f"{'pStart':>6s} {'xG':>5s} {'xA':>5s} {'pCS':>5s} {'xDC':>5s}")
            for pid, v in top:
                nm, pos, cost, tid = names[pid]
                print(f"  {nm[:16]:16s} {pj.POS_NAME[pos]:4s} {teams[tid]:5s} "
                      f"{cost/10:5.1f} {v['xpts']:5.2f} {v['p_start']:6.2f} "
                      f"{v['xgoals']:5.2f} {v['xassists']:5.2f} {v['p_cs']:5.2f} {v['xdefcon']:5.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
