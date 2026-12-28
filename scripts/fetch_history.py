#!/usr/bin/env python3
"""Load archived past seasons so the model can be backtested before a ball is kicked.

  python scripts/fetch_history.py --season 2025-26
  python scripts/fetch_history.py --season 2025-26 2024-25 --force

FPL's own API serves no per-gameweek history until matches are played, so
validating the model in pre-season needs an outside source. This pulls the
community archive (vaastav/Fantasy-Premier-League), which mirrors the same
fields the API returns during a season — including `xP`, FPL's own expected
points, which is the baseline the model has to beat to be worth anything.
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import db

BASE = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "data", "archive")
POS = {"GK": 1, "GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}


def fetch(season: str, path: str, force: bool = False) -> str:
    os.makedirs(CACHE, exist_ok=True)
    local = os.path.join(CACHE, f"{season}_{path.replace('/', '_')}")
    if os.path.exists(local) and not force and os.path.getsize(local) > 0:
        with open(local, "r", encoding="utf-8") as fh:
            return fh.read()
    url = f"{BASE}/{season}/{path}"
    req = urllib.request.Request(url, headers={"User-Agent": "fpl-agent-backtest"})
    # These files run to several megabytes; a short timeout silently truncates.
    with urllib.request.urlopen(req, timeout=180) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    with open(local, "w", encoding="utf-8") as fh:
        fh.write(raw)
    return raw


def _i(v, default=0):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


def _f(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def load_season(conn, season: str, force: bool = False) -> tuple[int, int]:
    # players_raw gives the season-id -> stable-code mapping.
    raw = fetch(season, "players_raw.csv", force)
    players = list(csv.DictReader(io.StringIO(raw)))
    conn.executemany(
        """INSERT INTO hist_player (season,element,code,web_name,position,team_name)
           VALUES (?,?,?,?,?,?)
           ON CONFLICT(season,element) DO UPDATE SET code=excluded.code""",
        [(season, _i(p["id"]), _i(p.get("code")), p.get("web_name"),
          _i(p.get("element_type")), p.get("team")) for p in players])

    gw_raw = fetch(season, "gws/merged_gw.csv", force)
    rows = list(csv.DictReader(io.StringIO(gw_raw)))
    payload = []
    for r in rows:
        payload.append((
            season, _i(r["element"]), _i(r.get("GW") or r.get("round")), _i(r.get("fixture")),
            _i(r.get("total_points")), _f(r.get("xP")), _i(r.get("value")),
            _i(r.get("minutes")), _i(r.get("starts")),
            _i(r.get("goals_scored")), _i(r.get("assists")), _i(r.get("clean_sheets")),
            _i(r.get("goals_conceded")), _i(r.get("saves")), _i(r.get("bonus")),
            _i(r.get("bps")), _i(r.get("yellow_cards")), _i(r.get("red_cards")),
            _f(r.get("expected_goals")), _f(r.get("expected_assists")),
            _f(r.get("expected_goals_conceded")), _f(r.get("defensive_contribution")),
            1 if str(r.get("was_home")).lower() == "true" else 0,
            _i(r.get("opponent_team")), r.get("team"),
        ))
    conn.executemany(
        """INSERT INTO hist_gw
           (season,element,gw,fixture,total_points,xp,value,minutes,starts,
            goals_scored,assists,clean_sheets,goals_conceded,saves,bonus,bps,
            yellow_cards,red_cards,expected_goals,expected_assists,
            expected_goals_conceded,defensive_contribution,was_home,opponent_team,team_name)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(season,element,gw,fixture) DO UPDATE SET
             total_points=excluded.total_points, minutes=excluded.minutes""",
        payload)
    return len(players), len(payload)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", nargs="+", default=["2025-26"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    db.init()
    with db.session() as conn:
        for season in args.season:
            print(f"loading {season}...")
            try:
                np_, ng = load_season(conn, season, args.force)
            except Exception as e:
                print(f"  ! {season} failed: {e}", file=sys.stderr)
                continue
            print(f"  players {np_} | player-gameweeks {ng}")
            gws = conn.execute(
                "SELECT COUNT(DISTINCT gw) FROM hist_gw WHERE season=?", (season,)).fetchone()[0]
            print(f"  gameweeks covered: {gws}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
