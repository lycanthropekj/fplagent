"""Keeping prices, injuries and squad values current.

FPL moves under you. Prices are re-evaluated once a day around 01:30 BST, but
injury news, suspensions and "chance of playing" percentages land at any hour —
usually right after a press conference, which is exactly when someone is looking
at their team.

A once-nightly sync means the app can be showing figures almost a day old: a
manager sees a player at £7.0m who now costs £7.1m, and a squad value that no
longer matches their real one. So a light refresh runs on a short interval and
touches only what actually changes hour to hour:

    now_cost, status, news, chance_of_playing, selected_by, form

Everything heavier — per-player history, full-season projections, backtests —
stays on the nightly job, because none of it moves between gameweeks.

The projection context is cached in the web process for speed, so it is rebuilt
whenever prices move. Without that the pages would keep serving yesterday's
numbers from memory no matter how fresh the database was.
"""
from __future__ import annotations

import threading
from datetime import datetime, timezone

from app import db, fpl_api

# FPL changes prices once a day and news whenever it likes. Ten minutes catches
# both quickly without hammering an API that publishes no rate limit.
REFRESH_SECONDS = 600

_state: dict = {"last_ok": None, "last_error": None, "price_changes": 0, "runs": 0}
_lock = threading.Lock()


def status() -> dict:
    with _lock:
        return dict(_state)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def refresh_prices(conn=None) -> dict:
    """Pull current prices and availability, and record what moved.

    Returns a summary including the individual price changes, so a rise or fall
    can be shown to the people it affects rather than silently applied.
    """
    boot = fpl_api.bootstrap(force=True)
    ts = _now()
    changes: list[dict] = []

    own = conn is None
    ctx = db.session() if own else None
    conn = ctx.__enter__() if own else conn
    try:
        before = {r["id"]: r["now_cost"] for r in conn.execute(
            "SELECT id, now_cost FROM player")}
        cur_gw = next((e["id"] for e in boot["events"] if e.get("is_current")), None)

        for p in boot["elements"]:
            old = before.get(p["id"])
            if old is not None and old != p["now_cost"]:
                changes.append({"player_id": p["id"], "name": p["web_name"],
                                "from": old, "to": p["now_cost"],
                                "delta": p["now_cost"] - old})
            conn.execute(
                """UPDATE player SET now_cost=?, status=?, news=?, chance_next=?,
                       pens_order=?, corners_order=?, freekicks_order=?,
                       event_points=?, total_points=?, form=?, updated_at=?
                     WHERE id=?""",
                (p["now_cost"], p.get("status"), p.get("news"),
                 p.get("chance_of_playing_next_round"), p.get("penalties_order"),
                 p.get("corners_and_indirect_freekicks_order"),
                 p.get("direct_freekicks_order"),
                 p.get("event_points") or 0, p.get("total_points") or 0,
                 _f(p.get("form"), 0.0), ts, p["id"]))

        # Only snapshot when something actually moved — the table is append-only
        # and a row per player per ten minutes would bury the signal.
        if changes:
            for p in boot["elements"]:
                conn.execute(
                    """INSERT OR IGNORE INTO player_snapshot
                       (player_id,captured_at,gw,now_cost,selected_by,form,total_points,
                        transfers_in_event,transfers_out_event)
                       VALUES (?,?,?,?,?,?,?,?,?)""",
                    (p["id"], ts, cur_gw, p["now_cost"],
                     _f(p.get("selected_by_percent")), _f(p.get("form")),
                     p.get("total_points"), p.get("transfers_in_event"),
                     p.get("transfers_out_event")))
    finally:
        if own:
            ctx.__exit__(None, None, None)

    return {"checked": len(boot["elements"]), "changes": changes, "at": ts}


def _f(v, default=None):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def run_once(on_change=None) -> dict:
    """One refresh, recording success or failure for the status endpoint."""
    try:
        res = refresh_prices()
    except Exception as e:                      # network blips must not kill the loop
        with _lock:
            _state["last_error"] = f"{type(e).__name__}: {e}"
            _state["runs"] += 1
        return {"ok": False, "error": str(e)}

    with _lock:
        _state["last_ok"] = res["at"]
        _state["last_error"] = None
        _state["price_changes"] += len(res["changes"])
        _state["runs"] += 1
    if res["changes"] and on_change:
        try:
            on_change(res)
        except Exception as e:
            # The caller rebuilds the app's projection cache here. If that throws
            # and the exception escapes, it unwinds the loop below and the daemon
            # thread dies — prices then stop updating for the rest of the season
            # with nothing to show for it. Record it and keep the loop alive.
            with _lock:
                _state["last_error"] = f"on_change: {type(e).__name__}: {e}"
            return {"ok": False, "error": str(e), **res}
    return {"ok": True, **res}


def start(on_change=None, interval: int = REFRESH_SECONDS) -> threading.Thread:
    """Background refresher. A daemon thread so it never blocks shutdown."""
    stop = threading.Event()

    def loop():
        # One immediate pass so a restart never serves stale prices.
        run_once(on_change)
        while not stop.wait(interval):
            run_once(on_change)

    t = threading.Thread(target=loop, name="price-refresh", daemon=True)
    t.start()
    t.stop_event = stop          # type: ignore[attr-defined]
    return t
