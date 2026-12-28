"""Does the candidate pruning ever cost us the optimal squad?

build_squad shortlists a few hundred of the ~590 players before handing the
problem to the solver. That is only safe if the true optimum is always inside the
shortlist, and a shortlist that quietly drops the right answer produces an
"optimal" squad that is nothing of the sort — with no error and no symptom.

This solves each scenario twice, once pruned and once over the whole player set,
and compares the objective the optimiser actually maximises. Run it after any
change to `_pool`.

    ./.venv/bin/python scripts/pool_check.py [path/to/fpl.db]

Read-only: it opens the database, writes nothing, and spends no API calls. Point
it at a copy if you would rather not touch the live file at all.
"""
from __future__ import annotations

import os
import sqlite3
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import optimizer as opt, projections as pj

DB = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "fpl.db")

# Budgets above £100.0m are not hypothetical: from GW2 a manager's budget is what
# their squad sells for plus the bank, which drifts upward as players appreciate.
# The pruning gap only ever appeared in those scenarios, which is why Gameweek 1
# looked fine.
SCENARIOS = [
    ("GW1 only,      £100.0m", 1, 1000),
    ("6-GW horizon,  £100.0m", 6, 1000),
    ("6-GW horizon,   £95.0m", 6, 950),
    ("6-GW horizon,   £85.0m", 6, 850),
    ("3-GW horizon,  £103.0m", 3, 1030),
    ("5-GW horizon,  £102.0m", 5, 1020),
]


def unpruned(players, xpts, gws, keep_ids=None, per_pos=45):
    return sorted(players)


def main() -> int:
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    ctx = pj.build_context(conn)

    players = {pid: dict(p) for pid, p in ctx.players.items()}
    gws_all = sorted(g for g in ctx.fixtures_by_gw if ctx.fixtures_by_gw[g])
    print(f"players: {len(players)}   gameweeks with fixtures: {len(gws_all)}")

    real_pool = opt._pool
    print(f"\n{'scenario':26} {'pool':>6} {'pruned':>9} {'full':>9} {'gap':>8} "
          f"{'gap %':>7} {'t pruned':>9} {'t full':>8}")
    print("-" * 92)

    worst = 0.0
    for label, horizon, budget in SCENARIOS:
        gws = gws_all[:horizon]
        xpts = {g: pj.project_gw(ctx, g) for g in gws}

        opt._pool = real_pool
        pool_size = len(real_pool(players, xpts, gws))
        t0 = time.perf_counter()
        a = opt.build_squad(players, xpts, gws, budget=budget)
        t_pruned = time.perf_counter() - t0

        opt._pool = unpruned
        t0 = time.perf_counter()
        b = opt.build_squad(players, xpts, gws, budget=budget)
        t_full = time.perf_counter() - t0
        opt._pool = real_pool

        gap = b["objective"] - a["objective"]
        pct = 100 * gap / b["objective"] if b["objective"] else 0.0
        worst = max(worst, pct)
        print(f"{label:26} {pool_size:6d} {a['objective']:9.2f} {b['objective']:9.2f} "
              f"{gap:8.2f} {pct:6.2f}% {t_pruned:8.2f}s {t_full:7.2f}s")

        for pid in sorted(set(b["squad"]) - set(a["squad"])) if gap > 0.01 else ():
            p = players[pid]
            where = "in pool" if pid in set(real_pool(players, xpts, gws)) else "NOT IN POOL"
            print(f"      only in the full solve: {p['web_name']:16} "
                  f"£{p['now_cost'] / 10:4.1f}m  {where}")

    print("-" * 92)
    print(f"worst shortfall from pruning: {worst:.2f}%")
    return 0 if worst < 0.01 else 1


if __name__ == "__main__":
    raise SystemExit(main())
