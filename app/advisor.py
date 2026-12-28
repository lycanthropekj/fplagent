"""Turning projections into a weekly recommendation a person can act on.

Produces, for one manager: the best legal XI, captain and vice, the transfer
worth making (and whether a hit pays for itself), chip guidance, and the risks
the model cannot see for itself.

That last section matters most. The model knows minutes rates and fixtures; it
does not know that a manager said "we'll assess him" in a Friday press
conference. So anything resting on a shaky assumption — a doubtful player, a
low start probability, a rotation-risk premium — is surfaced explicitly rather
than buried inside a confident-looking number.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

from app import optimizer as opt
from app import pricing
from app import projections as pj
from app import squad_rules as sr

HORIZON = 6


@dataclass
class Recommendation:
    gw: int
    xi: list = field(default_factory=list)
    bench: list = field(default_factory=list)
    formation: str = ""
    captain: dict | None = None
    vice: dict | None = None
    xpts: float = 0.0
    transfers: dict = field(default_factory=dict)
    chips: list = field(default_factory=list)
    risks: list = field(default_factory=list)
    squad_value: int = 0


def _player_view(conn: sqlite3.Connection) -> dict:
    rows = conn.execute(
        """SELECT p.*, t.short_name AS team_short FROM player p
             JOIN team t ON t.id = p.team_id"""
    ).fetchall()
    return {r["id"]: dict(r) for r in rows}


def _decorate(pid: int, meta: dict, gw_proj: dict) -> dict:
    p = meta[pid]
    pr = gw_proj.get(pid, {})
    return {
        "id": pid, "name": p["web_name"], "team": p["team_short"],
        "position": p["position"], "pos_name": pj.POS_NAME[p["position"]],
        "cost": p["now_cost"], "price": p["now_cost"] / 10.0,
        "xpts": round(pr.get("xpts", 0.0), 2),
        "p_start": round(pr.get("p_start", 0.0), 2),
        "p_cs": round(pr.get("p_cs", 0.0), 2),
        "n_fixtures": pr.get("n_fixtures", 0),
        "last_gw": p.get("event_points") or 0,
        "season": p.get("total_points") or 0,
        "form": round(p.get("form") or 0.0, 1),
        "status": p.get("status"), "news": p.get("news") or "",
    }


def assess_risks(meta: dict, squad: list[int], gw_proj: dict) -> list[dict]:
    """Flag the assumptions a human should check before trusting the plan."""
    risks = []
    for pid in squad:
        p = meta[pid]
        pr = gw_proj.get(pid, {})
        name = p["web_name"]
        status = p.get("status") or "a"

        if status in ("i", "s", "u", "n"):
            risks.append({"level": "high", "player": name,
                          "issue": p.get("news") or "flagged unavailable by FPL",
                          "action": "replace — he is projected at zero"})
        elif status == "d":
            risks.append({"level": "high", "player": name,
                          "issue": p.get("news") or "doubtful",
                          "action": "check the press conference before the deadline"})
        elif pr.get("n_fixtures", 0) == 0:
            risks.append({"level": "high", "player": name,
                          "issue": "no fixture this gameweek (blank)",
                          "action": "bench or transfer out"})
        elif pr.get("p_start", 0) < 0.55:
            risks.append({"level": "medium", "player": name,
                          "issue": f"start probability only {pr.get('p_start',0):.0%}",
                          "action": "rotation risk — confirm he is nailed"})
    return sorted(risks, key=lambda r: 0 if r["level"] == "high" else 1)


def chip_advice(meta: dict, squad: list[int], xpts: dict, gws: list[int],
                used: set[str] | None = None) -> list[dict]:
    """When to play each chip, and — just as important — when not to yet.

    Bench boost and triple captain are worth far more in a double gameweek, and
    free hit is worth most in a blank. Those are not confirmed until cup draws
    reshape the calendar mid-season, so early in the season the correct advice
    is usually 'hold', and this says so rather than inventing a week.
    """
    used = used or set()
    advice = []

    doubles = {g: sum(1 for p in squad if xpts.get(g, {}).get(p, {}).get("n_fixtures", 0) > 1)
               for g in gws}
    blanks = {g: sum(1 for p in squad if xpts.get(g, {}).get(p, {}).get("n_fixtures", 0) == 0)
              for g in gws}
    any_dgw = any(v > 0 for v in doubles.values())
    any_blank = any(v > 0 for v in blanks.values())

    if "3xc" not in used:
        best = max(gws, key=lambda g: max(
            (xpts.get(g, {}).get(p, {}).get("xpts", 0.0) for p in squad), default=0.0))
        top_pid = max(squad, key=lambda p: xpts.get(best, {}).get(p, {}).get("xpts", 0.0))
        gain = xpts.get(best, {}).get(top_pid, {}).get("xpts", 0.0)
        advice.append({
            "chip": "Triple Captain",
            "when": f"GW{best}" if any_dgw else "hold",
            "detail": (f"best window in this horizon is GW{best} on {meta[top_pid]['web_name']} "
                       f"(+{gain:.1f} pts over a normal captain)"),
            "note": None if any_dgw else
                    "no double gameweek in range — triple captain is worth roughly double "
                    "in a DGW, so holding is usually correct until the calendar is confirmed",
        })

    if "bboost" not in used:
        bench_by_gw = {}
        for g in gws:
            ranked = sorted(squad, key=lambda p: -xpts.get(g, {}).get(p, {}).get("xpts", 0.0))
            bench_by_gw[g] = sum(xpts.get(g, {}).get(p, {}).get("xpts", 0.0) for p in ranked[11:])
        best = max(gws, key=lambda g: bench_by_gw[g])
        advice.append({
            "chip": "Bench Boost",
            "when": f"GW{best}" if any_dgw else "hold",
            "detail": f"bench projects {bench_by_gw[best]:.1f} pts in GW{best}",
            "note": None if any_dgw else
                    "a bench worth boosting needs all four players with fixtures — "
                    "wait for a double gameweek",
        })

    if "freehit" not in used:
        best = max(gws, key=lambda g: blanks[g]) if any_blank else None
        advice.append({
            "chip": "Free Hit",
            "when": f"GW{best}" if any_blank else "hold",
            "detail": (f"{blanks[best]} of your squad blank in GW{best}" if any_blank
                       else "no blank gameweeks in range"),
            "note": None if any_blank else "save it for a blank gameweek",
        })

    if "wildcard" not in used:
        advice.append({
            "chip": "Wildcard",
            "when": "hold",
            "detail": "play when the squad needs 3+ transfers at once, or to attack a fixture swing",
            "note": "two wildcards this season — one must be used before GW19 or it is lost",
        })
    return advice


def recommend(conn: sqlite3.Connection, squad: list[int], gw: int, *,
              bank: int = 0, free_transfers: int = 1, chips_used: set[str] | None = None,
              horizon: int = HORIZON, max_transfers: int = 2,
              ctx: pj.Context | None = None,
              sell_values: dict | None = None) -> Recommendation:
    """The full weekly call for one manager."""
    ctx = ctx or pj.build_context(conn)
    meta = _player_view(conn)
    last_gw = max(ctx.fixtures_by_gw) if ctx.fixtures_by_gw else gw
    gws = [g for g in range(gw, min(gw + horizon, last_gw + 1))]
    xpts = {g: pj.project_gw(ctx, g) for g in gws}

    players = {pid: {"position": r.position, "team_id": r.team_id, "now_cost": r.price}
               for pid, r in ctx.rates.items()}

    rec = Recommendation(gw=gw)
    rec.squad_value = sum(meta[p]["now_cost"] for p in squad if p in meta)

    xi = opt.pick_xi(players, squad, xpts[gw])
    rec.xi = [_decorate(p, meta, xpts[gw]) for p in xi["xi"]]
    rec.bench = [_decorate(p, meta, xpts[gw]) for p in xi["bench"]]
    rec.formation = xi["formation"]
    rec.captain = _decorate(xi["captain"], meta, xpts[gw])
    rec.vice = _decorate(xi["vice"], meta, xpts[gw]) if xi["vice"] else None
    rec.xpts = round(xi["xpts"], 2)

    # A transfer is only recommended if it beats leaving the squad alone, so the
    # no-move case is solved too and the gain is the difference between them.
    try:
        plan = opt.plan_transfers(
            players, xpts, gws, current=squad, bank=bank, sell_values=sell_values,
            free_transfers=free_transfers, max_transfers=max_transfers)
        no_move = opt.plan_transfers(
            players, xpts, gws, current=squad, bank=bank, sell_values=sell_values,
            free_transfers=free_transfers, max_transfers=0)
        gain = (plan["objective"] or 0) - (no_move["objective"] or 0)
        rec.transfers = {
            "out": [_decorate(p, meta, xpts[gw]) for p in plan["out"]],
            "in": [_decorate(p, meta, xpts[gw]) for p in plan["in"]],
            "hits": plan["hits"],
            "gain": round(gain, 2),
            "worth_it": gain > 0.5,
            "squad_after": plan["squad"],
        }
    except opt.Infeasible as e:
        rec.transfers = {"error": str(e), "out": [], "in": [], "hits": 0, "gain": 0.0,
                         "worth_it": False}

    rec.chips = chip_advice(meta, squad, xpts, gws, used=chips_used)
    rec.risks = assess_risks(meta, squad, xpts[gw])
    return rec


# --- the recommendations page -----------------------------------------------

WATCH_HORIZON = 5


def fixture_run(ctx: pj.Context, team_id: int, gws: list[int]) -> dict:
    """How kind the next few fixtures are to one team.

    Expressed as expected goals for and against across the run, which is what
    the projection model actually reacts to — rather than FPL's 1-5 difficulty
    rating, which is a rounder number than the model deserves.
    """
    scored = conceded = 0.0
    games = blanks = doubles = 0
    for gw in gws:
        played = 0
        for f in ctx.fixtures_by_gw.get(gw, []):
            if f["team_h"] == team_id:
                scored += pj.expected_goals(ctx, team_id, f["team_a"], True)
                conceded += pj.expected_goals(ctx, f["team_a"], team_id, False)
                played += 1
            elif f["team_a"] == team_id:
                scored += pj.expected_goals(ctx, team_id, f["team_h"], False)
                conceded += pj.expected_goals(ctx, f["team_h"], team_id, True)
                played += 1
        games += played
        # Counted per gameweek, not as weeks-minus-games: a team playing twice
        # in one week would otherwise report minus one blank.
        if played == 0:
            blanks += 1
        elif played > 1:
            doubles += 1
    n = max(1, games)
    return {"games": games, "xg_for": scored / n, "xg_against": conceded / n,
            "blanks": blanks, "doubles": doubles}


def squad_watch(conn: sqlite3.Connection, squad: list[int], gw: int, *,
                ctx: pj.Context, budget: int = 1000,
                sell_values: dict | None = None,
                horizon: int = WATCH_HORIZON) -> list[dict]:
    """Rank the manager's own players by how much they should worry about them.

    Every entry carries a reason and, where one exists, the best replacement
    they can actually afford — an alert with no action attached is just noise.
    Concerns are additive so a player who is both rotation-risk *and* facing a
    hard run rises above one who is merely either.
    """
    meta = _player_view(conn)
    sell_values = sell_values or {}
    last_gw = max(ctx.fixtures_by_gw) if ctx.fixtures_by_gw else gw
    gws = list(range(gw, min(gw + horizon, last_gw + 1)))
    xpts = {g: pj.project_gw(ctx, g) for g in gws}

    def horizon_pts(pid: int) -> float:
        return sum(xpts[g].get(pid, {}).get("xpts", 0.0) for g in gws)

    # Whether a replacement is actually available is a legality question, not an
    # arithmetic one: it has to clear the budget *and* the three-per-club cap.
    # squad_rules owns that rule for the builder and the save path, so it owns it
    # here too — an upgrade this file waved through on price alone could be one
    # the game refuses to let the manager make.
    rules_players = sr.from_rows(
        [{"id": pid, "position": m["position"], "team": m["team_short"],
          "now_cost": m["now_cost"]} for pid, m in meta.items()],
        sell_values=sell_values)
    picked = {p for p in squad if p in meta}

    out = []
    for pid in squad:
        if pid not in meta:
            continue
        p = meta[pid]
        pr = xpts[gw].get(pid, {})
        mine = horizon_pts(pid)
        run = fixture_run(ctx, p["team_id"], gws)
        concerns, score = [], 0.0

        status = p.get("status") or "a"
        if status in ("i", "s", "u", "n"):
            concerns.append({"level": "high",
                             "text": p.get("news") or "flagged unavailable by FPL"})
            score += 10
        elif status == "d":
            concerns.append({"level": "high",
                             "text": p.get("news") or "doubtful for the next match"})
            score += 6

        p_start = pr.get("p_start", 0.0)
        if p_start < 0.55:
            concerns.append({"level": "medium",
                             "text": f"only a {p_start:.0%} chance of starting"})
            score += 4 * (0.55 - p_start) / 0.55

        if run["blanks"]:
            concerns.append({"level": "high",
                             "text": f"blanks in {run['blanks']} of the next {len(gws)} gameweeks"})
            score += 3 * run["blanks"]
        if run.get("doubles"):
            # Not a concern — the opposite — but worth knowing before selling.
            concerns.append({"level": "low",
                             "text": f"plays twice in {run['doubles']} of the next "
                                     f"{len(gws)} gameweeks, so worth holding"})
            score -= 2 * run["doubles"]

        # A hard run matters differently by position.
        if p["position"] in (pj.GKP, pj.DEF) and run["xg_against"] > 1.55:
            concerns.append({"level": "low",
                             "text": f"tough run — {run['xg_against']:.1f} goals conceded "
                                     f"expected per game over the next {len(gws)}"})
            score += 1.5
        if p["position"] in (pj.MID, pj.FWD) and run["xg_for"] < 1.15:
            concerns.append({"level": "low",
                             "text": f"tough run — his side project only "
                                     f"{run['xg_for']:.1f} goals a game over the next {len(gws)}"})
            score += 1.5

        # Is there a better player at the same position they could legally sign?
        best, best_pts = None, mine
        for oid, o in meta.items():
            if oid in squad or o["position"] != p["position"]:
                continue
            if (o.get("status") or "a") != "a":
                continue
            pts = horizon_pts(oid)
            if pts <= best_pts + 0.5:
                continue            # not enough of a gain to bother mentioning
            if sr.can_swap(rules_players, picked, pid, oid, budget=budget):
                continue            # cannot afford them, or the club cap forbids it
            best, best_pts = oid, pts
        if best:
            gain = best_pts - mine
            concerns.append({
                "level": "medium" if gain > 3 else "low",
                "text": f"{meta[best]['web_name']} projects {gain:.1f} more over "
                        f"{len(gws)} gameweeks for £{meta[best]['now_cost']/10:.1f}m"})
            score += min(6.0, gain)

        if not concerns:
            continue
        out.append({
            "player": _decorate(pid, meta, xpts[gw]),
            "horizon_pts": round(mine, 1),
            "fixture_run": {k: (round(v, 2) if isinstance(v, float) else v)
                            for k, v in run.items()},
            "concerns": concerns,
            "score": round(score, 2),
            "worst": ("high" if any(c["level"] == "high" for c in concerns)
                      else "medium" if any(c["level"] == "medium" for c in concerns)
                      else "low"),
            "upgrade": _decorate(best, meta, xpts[gw]) if best else None,
            "upgrade_gain": round(best_pts - mine, 1) if best else None,
        })
    return sorted(out, key=lambda r: -r["score"])


def best_squad(conn: sqlite3.Connection, gw: int, *, ctx: pj.Context,
               horizon: int = 1, budget: int = 1000,
               compare_to: list[int] | None = None,
               sell_values: dict | None = None) -> dict:
    """The strongest legal squad over `horizon` gameweeks, and how yours differs.

    Two horizons tell different stories. Over one gameweek the answer chases
    this weekend's fixtures; over five it favours players with a good run and
    ignores a single kind draw. Where the two disagree is usually where a
    transfer decision actually lives.
    """
    meta = _player_view(conn)
    last_gw = max(ctx.fixtures_by_gw) if ctx.fixtures_by_gw else gw
    gws = list(range(gw, min(gw + horizon, last_gw + 1)))
    xpts = {g: pj.project_gw(ctx, g) for g in gws}
    players = {pid: {"position": r.position, "team_id": r.team_id, "now_cost": r.price}
               for pid, r in ctx.rates.items()}

    res = opt.build_squad(players, xpts, gws, budget=budget)
    squad = res["squad"]
    xi = opt.pick_xi(players, squad, xpts[gw])

    out = {
        "horizon": len(gws), "gws": gws,
        "squad": [_decorate(p, meta, xpts[gw]) for p in squad],
        "xi": [_decorate(p, meta, xpts[gw]) for p in xi["xi"]],
        "bench": [_decorate(p, meta, xpts[gw]) for p in xi["bench"]],
        "captain": _decorate(xi["captain"], meta, xpts[gw]),
        "formation": xi["formation"],
        "cost": res["cost"],
        "projected": round(res["objective"] or 0.0, 1),
    }

    if compare_to:
        mine = [p for p in compare_to if p in players]
        yours = opt.evaluate_squad(players, xpts, gws, mine)
        keep = set(mine) & set(squad)
        out["yours"] = {
            "projected": round(yours, 1),
            "gap": round((res["objective"] or 0.0) - yours, 1),
            "shared": len(keep),
            "changes": len(set(squad) - set(mine)),
            "out": [_decorate(p, meta, xpts[gw]) for p in sorted(set(mine) - set(squad))],
            "in": [_decorate(p, meta, xpts[gw]) for p in sorted(set(squad) - set(mine))],
        }
    return out
