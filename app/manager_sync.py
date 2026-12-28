"""Pull a manager's squad and season record straight from FPL.

Given a manager id, everything else is automatic. What is available depends on
where the season has got to, and the difference matters:

  /entry/{id}/                  works immediately, even in pre-season
  /entry/{id}/history/          works, but `current` is empty until GW1 scores
  /entry/{id}/event/{gw}/picks/ 404s until that gameweek's deadline has passed

So a manager id can be validated and confirmed the moment someone types it —
we read back their real team name, which catches a typo instantly — while the
squad itself only starts arriving once the season is underway. Before then the
pick-list and screenshot routes are the way in.

Nothing here needs a login or a session cookie: these are public read-only
endpoints, and the app never asks anyone for their FPL password.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

from app import fpl_api


class ManagerError(Exception):
    """Something the user should see, phrased for a human."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate(manager_id: int) -> dict:
    """Confirm a manager id exists and return who it belongs to.

    Echoing the team name back is the whole point — a mistyped id is otherwise
    indistinguishable from a correct one until squads start arriving wrong.
    """
    try:
        d = fpl_api.entry(int(manager_id), force=True)
    except fpl_api.FPLError as e:
        if "404" in str(e):
            raise ManagerError(f"No FPL manager with id {manager_id}. "
                               "It is the number in the URL of your Points page.") from e
        raise ManagerError(f"Could not reach FPL to check that id: {e}") from e
    except (TypeError, ValueError) as e:
        raise ManagerError("Manager id must be a number.") from e

    first = (d.get("player_first_name") or "").strip()
    last = (d.get("player_last_name") or "").strip()
    return {
        "manager_id": int(manager_id),
        "name": f"{first} {last}".strip() or None,
        "team_name": d.get("name"),
        "started_event": d.get("started_event"),
        "overall_points": d.get("summary_overall_points"),
        "overall_rank": d.get("summary_overall_rank"),
    }


def sync_history(conn: sqlite3.Connection, user_id: int, manager_id: int) -> int:
    """Store the manager's per-gameweek season record. Returns rows written."""
    try:
        hist = fpl_api.entry_history(int(manager_id), force=True)
    except fpl_api.FPLError as e:
        raise ManagerError(f"Could not fetch history for manager {manager_id}: {e}") from e

    rows = []
    for h in hist.get("current", []):
        rows.append((user_id, h.get("event"), h.get("points"), h.get("total_points"),
                     h.get("overall_rank"), h.get("rank"), h.get("bank"), h.get("value"),
                     h.get("event_transfers"), h.get("event_transfers_cost"),
                     h.get("points_on_bench"), None, _now()))
    if rows:
        conn.executemany(
            """INSERT INTO manager_gw
               (user_id,gw,points,total_points,overall_rank,gw_rank,bank,team_value,
                transfers,transfer_cost,bench_points,chip,synced_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(user_id,gw) DO UPDATE SET
                 points=excluded.points, total_points=excluded.total_points,
                 overall_rank=excluded.overall_rank, gw_rank=excluded.gw_rank,
                 bank=excluded.bank, team_value=excluded.team_value,
                 transfers=excluded.transfers, transfer_cost=excluded.transfer_cost,
                 bench_points=excluded.bench_points, synced_at=excluded.synced_at""",
            rows)

    # Chips are reported separately from the gameweek rows.
    for c in hist.get("chips", []):
        conn.execute("UPDATE manager_gw SET chip=? WHERE user_id=? AND gw=?",
                     (c.get("name"), user_id, c.get("event")))
        conn.execute(
            "INSERT OR IGNORE INTO chip_used (user_id, chip, gw) VALUES (?,?,?)",
            (user_id, c.get("name"), c.get("event")))
    return len(rows)


def latest_available_gw(conn: sqlite3.Connection) -> int | None:
    """The most recent gameweek whose deadline has passed, or None pre-season."""
    r = conn.execute(
        """SELECT MAX(id) AS gw FROM gameweek
            WHERE deadline_time IS NOT NULL AND deadline_time <= ?""",
        (_now(),)).fetchone()
    return r["gw"] if r and r["gw"] else None


def fetch_picks(conn: sqlite3.Connection, manager_id: int, gw: int) -> dict:
    """A manager's 15 for a gameweek, as stored slots."""
    try:
        data = fpl_api.entry_picks(int(manager_id), gw, force=True)
    except fpl_api.FPLError as e:
        raise ManagerError(
            f"FPL has no squad for manager {manager_id} in GW{gw} yet "
            f"(picks only exist once the deadline has passed)") from e

    picks = [{"player_id": p["element"], "slot": p["position"],
              "is_captain": bool(p.get("is_captain")),
              "is_vice": bool(p.get("is_vice_captain"))}
             for p in data.get("picks", [])]
    ent = data.get("entry_history", {}) or {}
    return {
        "picks": picks, "chip": data.get("active_chip"),
        "bank": ent.get("bank") or 0, "team_value": ent.get("value") or 0,
        "gw": gw,
    }


def sync_user(conn: sqlite3.Connection, user_id: int, *, save_squad=None) -> dict:
    """Refresh everything derivable from a user's manager id.

    Designed to be safe to run on a schedule: a manager id that is simply too
    early in the season is a normal outcome reported in the result, not an
    error that aborts the nightly job for everyone else.
    """
    u = conn.execute("SELECT * FROM app_user WHERE id=?", (user_id,)).fetchone()
    if not u:
        raise ManagerError("no such user")
    if not u["manager_id"]:
        return {"ok": False, "reason": "no manager id saved"}

    out: dict = {"ok": True, "user": u["name"], "manager_id": u["manager_id"]}

    info = validate(u["manager_id"])
    conn.execute(
        """UPDATE app_user SET manager_name=?, manager_team_name=?, last_sync=? WHERE id=?""",
        (info["name"], info["team_name"], _now(), user_id))
    out["team_name"] = info["team_name"]

    out["history_gws"] = sync_history(conn, user_id, u["manager_id"])

    gw = latest_available_gw(conn)
    if gw is None:
        out["squad"] = "not yet — no gameweek deadline has passed"
        return out
    try:
        res = fetch_picks(conn, u["manager_id"], gw)
    except ManagerError as e:
        out["squad"] = str(e)
        return out

    if save_squad and res["picks"]:
        ids = [p["player_id"] for p in sorted(res["picks"], key=lambda x: x["slot"])]
        cap = next((p["player_id"] for p in res["picks"] if p["is_captain"]), None)
        vice = next((p["player_id"] for p in res["picks"] if p["is_vice"]), None)
        save_squad(conn, user_id, gw, ids, source="manager_id",
                   bank=res["bank"], captain_id=cap, vice_id=vice)
        out["squad"] = f"imported {len(ids)} players from GW{gw}"
    return out


def sync_all(conn: sqlite3.Connection, *, save_squad=None) -> list[dict]:
    """Nightly refresh for every user who has supplied a manager id."""
    users = conn.execute(
        "SELECT id FROM app_user WHERE manager_id IS NOT NULL").fetchall()
    results = []
    for u in users:
        try:
            results.append(sync_user(conn, u["id"], save_squad=save_squad))
        except ManagerError as e:
            # One bad id must not stop the rest of the office being updated.
            results.append({"ok": False, "user_id": u["id"], "error": str(e)})
    return results
