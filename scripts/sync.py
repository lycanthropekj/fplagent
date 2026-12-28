#!/usr/bin/env python3
"""Pull FPL data into the local DB.

  python scripts/sync.py              # teams, players, fixtures, snapshot
  python scripts/sync.py --history    # also per-player season + GW history (slow, cached)
  python scripts/sync.py --force      # bypass cache TTLs

Run this at least once a day. The snapshot table is append-only and is the only
record of price/ownership movement that will ever exist — FPL does not serve
historical prices, so a day not synced is a day permanently lost.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import db, fpl_api


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _num(v, cast=float, default=None):
    """FPL sends numbers as strings, nulls as None, and blanks as ''."""
    if v is None or v == "":
        return default
    try:
        return cast(v)
    except (TypeError, ValueError):
        return default


def sync_core(conn, boot: dict, fixtures: list[dict]) -> tuple[int, int]:
    ts = _now()

    for t in boot["teams"]:
        conn.execute(
            """INSERT INTO team (id,name,short_name,strength_attack_home,strength_attack_away,
                                 strength_defence_home,strength_defence_away)
               VALUES (?,?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET
                 name=excluded.name, short_name=excluded.short_name,
                 strength_attack_home=excluded.strength_attack_home,
                 strength_attack_away=excluded.strength_attack_away,
                 strength_defence_home=excluded.strength_defence_home,
                 strength_defence_away=excluded.strength_defence_away""",
            (t["id"], t["name"], t["short_name"], t.get("strength_attack_home"),
             t.get("strength_attack_away"), t.get("strength_defence_home"),
             t.get("strength_defence_away")),
        )

    for e in boot["events"]:
        conn.execute(
            """INSERT INTO gameweek (id,name,deadline_time,is_current,is_next,finished)
               VALUES (?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET
                 name=excluded.name, deadline_time=excluded.deadline_time,
                 is_current=excluded.is_current, is_next=excluded.is_next,
                 finished=excluded.finished""",
            (e["id"], e["name"], e["deadline_time"], int(bool(e.get("is_current"))),
             int(bool(e.get("is_next"))), int(bool(e.get("finished")))),
        )

    cur_gw = next((e["id"] for e in boot["events"] if e.get("is_current")), None)

    for p in boot["elements"]:
        conn.execute(
            """INSERT INTO player (id,code,web_name,first_name,second_name,team_id,position,
                                   now_cost,status,news,chance_next,pens_order,corners_order,
                                   freekicks_order,event_points,total_points,form,updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET
                 web_name=excluded.web_name, team_id=excluded.team_id,
                 position=excluded.position, now_cost=excluded.now_cost,
                 status=excluded.status, news=excluded.news,
                 chance_next=excluded.chance_next, pens_order=excluded.pens_order,
                 corners_order=excluded.corners_order,
                 freekicks_order=excluded.freekicks_order,
                 event_points=excluded.event_points, total_points=excluded.total_points,
                 form=excluded.form, updated_at=excluded.updated_at""",
            (p["id"], p.get("code"), p["web_name"], p.get("first_name"), p.get("second_name"),
             p["team"], p["element_type"], p["now_cost"], p.get("status"), p.get("news"),
             p.get("chance_of_playing_next_round"), p.get("penalties_order"),
             p.get("corners_and_indirect_freekicks_order"), p.get("direct_freekicks_order"),
             p.get("event_points") or 0, p.get("total_points") or 0,
             _num(p.get("form"), float, 0.0), ts),
        )
        conn.execute(
            """INSERT OR IGNORE INTO player_snapshot
               (player_id,captured_at,gw,now_cost,selected_by,form,total_points,
                transfers_in_event,transfers_out_event)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (p["id"], ts, cur_gw, p["now_cost"], _num(p.get("selected_by_percent")),
             _num(p.get("form")), p.get("total_points"), p.get("transfers_in_event"),
             p.get("transfers_out_event")),
        )

    for f in fixtures:
        conn.execute(
            """INSERT INTO fixture (id,gw,kickoff_time,team_h,team_a,team_h_difficulty,
                                    team_a_difficulty,team_h_score,team_a_score,finished)
               VALUES (?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET
                 gw=excluded.gw, kickoff_time=excluded.kickoff_time,
                 team_h_score=excluded.team_h_score, team_a_score=excluded.team_a_score,
                 finished=excluded.finished""",
            (f["id"], f.get("event"), f.get("kickoff_time"), f["team_h"], f["team_a"],
             f.get("team_h_difficulty"), f.get("team_a_difficulty"),
             f.get("team_h_score"), f.get("team_a_score"), int(bool(f.get("finished")))),
        )

    return len(boot["elements"]), len(fixtures)


def sync_history(conn, boot: dict, force: bool = False, delay: float = 0.12) -> tuple[int, int]:
    """Per-player history. 572 requests, cached 24h — slow the first time only."""
    seasons = gws = 0
    players = boot["elements"]
    for i, p in enumerate(players, 1):
        try:
            es = fpl_api.element_summary(p["id"], force=force)
        except fpl_api.FPLError as e:
            print(f"  ! player {p['id']} {p['web_name']}: {e}", file=sys.stderr)
            continue

        for h in es.get("history_past", []):
            conn.execute(
                """INSERT INTO player_season
                   (player_code,season_name,minutes,starts,total_points,goals_scored,assists,
                    clean_sheets,goals_conceded,saves,bonus,bps,yellow_cards,red_cards,
                    expected_goals,expected_assists,expected_goals_conceded,
                    defensive_contribution,start_cost,end_cost)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(player_code,season_name) DO UPDATE SET
                     minutes=excluded.minutes, total_points=excluded.total_points""",
                (h["element_code"], h["season_name"], h.get("minutes"), h.get("starts"),
                 h.get("total_points"), h.get("goals_scored"), h.get("assists"),
                 h.get("clean_sheets"), h.get("goals_conceded"), h.get("saves"),
                 h.get("bonus"), h.get("bps"), h.get("yellow_cards"), h.get("red_cards"),
                 _num(h.get("expected_goals")), _num(h.get("expected_assists")),
                 _num(h.get("expected_goals_conceded")), _num(h.get("defensive_contribution")),
                 h.get("start_cost"), h.get("end_cost")),
            )
            seasons += 1

        for h in es.get("history", []):
            conn.execute(
                """INSERT INTO player_gw
                   (player_id,gw,fixture_id,minutes,total_points,goals_scored,assists,
                    clean_sheets,goals_conceded,saves,bonus,bps,expected_goals,expected_assists,
                    expected_goals_conceded,defensive_contribution,was_home,opponent_team)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(player_id,gw,fixture_id) DO UPDATE SET
                     minutes=excluded.minutes, total_points=excluded.total_points""",
                (p["id"], h["round"], h.get("fixture"), h.get("minutes"), h.get("total_points"),
                 h.get("goals_scored"), h.get("assists"), h.get("clean_sheets"),
                 h.get("goals_conceded"), h.get("saves"), h.get("bonus"), h.get("bps"),
                 _num(h.get("expected_goals")), _num(h.get("expected_assists")),
                 _num(h.get("expected_goals_conceded")), _num(h.get("defensive_contribution")),
                 int(bool(h.get("was_home"))), h.get("opponent_team")),
            )
            gws += 1

        if i % 100 == 0:
            print(f"  ...{i}/{len(players)} players")
            conn.commit()
        time.sleep(delay)
    return seasons, gws


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", action="store_true", help="also pull per-player history")
    ap.add_argument("--force", action="store_true", help="bypass cache TTLs")
    args = ap.parse_args()

    db.init()
    print("fetching bootstrap-static + fixtures...")
    boot = fpl_api.bootstrap(force=args.force)
    fx = fpl_api.fixtures(force=args.force)

    with db.session() as conn:
        n_players, n_fx = sync_core(conn, boot, fx)
        print(f"  players {n_players} | fixtures {n_fx} | snapshot written")

        if args.history:
            print("fetching per-player history (cached 24h)...")
            s, g = sync_history(conn, boot, force=args.force)
            print(f"  season rows {s} | gameweek rows {g}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
