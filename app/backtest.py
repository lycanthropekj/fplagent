"""Walk-forward backtesting against completed seasons.

The whole value of this file rests on one property: **no look-ahead**. To
project gameweek *n*, it may use only what was knowable before gameweek *n*
kicked off. Estimating a player's rates from the full season and then
"predicting" gameweek 10 of that same season produces a model that looks
extraordinary and is worthless. Every rate here is accumulated strictly from
rounds `< target_gw`.

Two other choices matter:

**It reuses the shipping scoring code.** `pj.project_player_fixture` is called
directly, with a `Context` and `Rates` assembled from historical data. A
reimplementation would validate a model that nobody runs.

**It reports against baselines, not in isolation.** An RMSE of 2.4 means
nothing on its own. It means something next to FPL's own published `xP`, and
next to "just rank players by price". A model that cannot beat those is not
earning its complexity, and this will say so plainly.

Subsetting is also deliberate. Roughly half of any gameweek's player pool are
squad filler who score 0-2, and predicting them correctly is free credit that
flatters every model. Metrics are therefore reported both across everyone with
a fixture and across the players the model *itself* expected to start — the
second being the population a manager actually chooses between, and selected
ex-ante so it introduces no hindsight.
"""
from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone

from app import projections as pj

BURN_IN = 5          # gameweeks of within-season data before the model is scored
PRIOR_GAMES = 5.0    # shrinkage on team strength, in matches
LEAGUE_GOALS = 1.40  # per team per game, used as the strength prior


# --- statistics (no scipy on this box) --------------------------------------

def _ranks(xs: list[float]) -> list[float]:
    """Ranks with ties averaged, which is what Spearman requires."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def pearson(a: list[float], b: list[float]) -> float:
    n = len(a)
    if n < 2:
        return float("nan")
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((x - mb) ** 2 for x in b)
    if va <= 0 or vb <= 0:
        return float("nan")
    cov = sum((a[i] - ma) * (b[i] - mb) for i in range(n))
    return cov / math.sqrt(va * vb)


def spearman(a: list[float], b: list[float]) -> float:
    return pearson(_ranks(a), _ranks(b))


def rmse(pred: list[float], act: list[float]) -> float:
    if not pred:
        return float("nan")
    return math.sqrt(sum((p - a) ** 2 for p, a in zip(pred, act)) / len(pred))


def mae(pred: list[float], act: list[float]) -> float:
    if not pred:
        return float("nan")
    return sum(abs(p - a) for p, a in zip(pred, act)) / len(pred)


def top_n_precision(pred: list[float], act: list[float], n: int = 20) -> float:
    """Of the model's top n, how many were genuinely in the actual top n."""
    if len(pred) < n:
        return float("nan")
    idx = list(range(len(pred)))
    top_pred = set(sorted(idx, key=lambda i: -pred[i])[:n])
    top_act = set(sorted(idx, key=lambda i: -act[i])[:n])
    return len(top_pred & top_act) / n


# --- historical context -----------------------------------------------------

@dataclass
class HistState:
    """Everything knowable about a season up to (but excluding) a gameweek."""
    season: str
    upto_gw: int
    ctx: pj.Context = field(default_factory=pj.Context)
    rates: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    team_ids: dict = field(default_factory=dict)


def _team_strength(conn: sqlite3.Connection, season: str, upto_gw: int) -> tuple[dict, dict, dict]:
    """Attack and defence multipliers from results so far this season.

    Early on there is barely any evidence, so each team is shrunk hard toward
    the league average — at gameweek 6 a team with one thrashing to its name
    should not be modelled as a juggernaut.
    """
    rows = conn.execute(
        """SELECT team_name, opponent_team, was_home,
                  AVG(goals_conceded) AS gc, gw, fixture
             FROM hist_gw
            WHERE season=? AND gw < ? AND minutes > 0
            GROUP BY season, gw, fixture, team_name""",
        (season, upto_gw)).fetchall()

    # Goals conceded is recorded per player, so one row per team per fixture
    # after the group-by. Goals scored by a team = goals conceded by opponent.
    per_team: dict[str, dict] = {}
    fixtures: dict[tuple, dict] = {}
    for r in rows:
        key = (r["gw"], r["fixture"])
        side = "h" if r["was_home"] else "a"
        fixtures.setdefault(key, {})[side] = {"team": r["team_name"], "conceded": r["gc"] or 0.0}

    for key, sides in fixtures.items():
        if "h" not in sides or "a" not in sides:
            continue
        h, a = sides["h"], sides["a"]
        for me, opp, is_home in ((h, a, True), (a, h, False)):
            d = per_team.setdefault(me["team"], {"gf_h": 0.0, "ga_h": 0.0, "n_h": 0,
                                                 "gf_a": 0.0, "ga_a": 0.0, "n_a": 0})
            # What I scored is what my opponent conceded.
            if is_home:
                d["gf_h"] += opp["conceded"]; d["ga_h"] += me["conceded"]; d["n_h"] += 1
            else:
                d["gf_a"] += opp["conceded"]; d["ga_a"] += me["conceded"]; d["n_a"] += 1

    att, dfn = {}, {}
    ids = {name: i for i, name in enumerate(sorted(per_team), start=1)}
    for name, d in per_team.items():
        tid = ids[name]
        for is_home, gf, ga, n in ((True, d["gf_h"], d["ga_h"], d["n_h"]),
                                   (False, d["gf_a"], d["ga_a"], d["n_a"])):
            gf_rate = (gf + PRIOR_GAMES * LEAGUE_GOALS) / (n + PRIOR_GAMES)
            ga_rate = (ga + PRIOR_GAMES * LEAGUE_GOALS) / (n + PRIOR_GAMES)
            att[(tid, is_home)] = gf_rate / LEAGUE_GOALS
            dfn[(tid, is_home)] = ga_rate / LEAGUE_GOALS
    return att, dfn, ids


def _rates_upto(conn: sqlite3.Connection, season: str, upto_gw: int,
                team_ids: dict) -> tuple[dict, dict, dict]:
    """Per-90 rates from this season's completed gameweeks only."""
    rows = conn.execute(
        """SELECT h.element, p.position, p.web_name, h.team_name,
                  SUM(h.minutes) AS mins, SUM(h.starts) AS starts,
                  SUM(h.expected_goals) AS xg, SUM(h.expected_assists) AS xa,
                  SUM(h.defensive_contribution) AS dc, SUM(h.saves) AS sv,
                  SUM(h.bonus) AS bn, SUM(h.yellow_cards) AS yc,
                  COUNT(*) AS apps, MAX(h.value) AS value,
                  SUM(h.total_points) AS pts
             FROM hist_gw h
             JOIN hist_player p ON p.season=h.season AND p.element=h.element
            WHERE h.season=? AND h.gw < ?
            GROUP BY h.element""",
        (season, upto_gw)).fetchall()

    # Recent form: mean points over the three most recent gameweeks. This is
    # the signal most managers actually act on, so it is the baseline the model
    # has to beat to justify existing.
    form_rows = conn.execute(
        """SELECT element, AVG(total_points) AS f FROM hist_gw
            WHERE season=? AND gw < ? AND gw >= ?
            GROUP BY element""",
        (season, upto_gw, max(1, upto_gw - 3))).fetchall()
    form = {r["element"]: (r["f"] or 0.0) for r in form_rows}

    # Positional priors from the same window, so they are also look-ahead free.
    pri: dict[int, dict] = {}
    agg: dict[int, dict] = {}
    for r in rows:
        pos = r["position"] or 3
        a = agg.setdefault(pos, {"mins": 0.0, "xg": 0.0, "xa": 0.0, "dc": 0.0,
                                 "sv": 0.0, "bn": 0.0, "yc": 0.0})
        if (r["mins"] or 0) >= 270:   # only established players inform the prior
            a["mins"] += r["mins"] or 0
            for k, col in (("xg", "xg"), ("xa", "xa"), ("dc", "dc"),
                           ("sv", "sv"), ("bn", "bn"), ("yc", "yc")):
                a[k] += r[col] or 0.0
    for pos in (1, 2, 3, 4):
        a = agg.get(pos, {"mins": 0.0})
        n90 = max(1.0, a.get("mins", 0.0) / 90.0)
        pri[pos] = {"xg90": a.get("xg", 0.0) / n90, "xa90": a.get("xa", 0.0) / n90,
                    "defcon90": a.get("dc", 0.0) / n90, "saves90": a.get("sv", 0.0) / n90,
                    "bonus90": a.get("bn", 0.0) / n90, "yellow90": a.get("yc", 0.0) / n90}

    rates, meta = {}, {}
    for r in rows:
        pos = r["position"] or 3
        p = pri[pos]
        n90 = (r["mins"] or 0) / 90.0

        def shrink(total, prior):
            return ((total or 0.0) + pj.K_SHRINK * prior) / (n90 + pj.K_SHRINK)

        apps = max(1, r["apps"] or 1)
        start_rate = min(0.97, (r["starts"] or 0) / apps)
        rates[r["element"]] = pj.Rates(
            player_id=r["element"], position=pos,
            team_id=team_ids.get(r["team_name"], 0), price=r["value"] or 40,
            xg90=shrink(r["xg"], p["xg90"]), xa90=shrink(r["xa"], p["xa90"]),
            defcon90=shrink(r["dc"], p["defcon90"]), saves90=shrink(r["sv"], p["saves90"]),
            bonus90=shrink(r["bn"], p["bonus90"]), yellow90=shrink(r["yc"], p["yellow90"]),
            start_rate=start_rate, weighted_90s=n90, has_history=n90 > 0,
        )
        n90 = max(1e-9, n90)
        meta[r["element"]] = {
            "name": r["web_name"], "position": pos, "team": r["team_name"],
            "value": r["value"] or 40,
            # Points per 90 to date, the "just look at the table" baseline.
            "ppg": (r["pts"] or 0) / n90 if (r["mins"] or 0) > 0 else 0.0,
            "form": form.get(r["element"], 0.0),
        }
    return rates, meta, pri


def state_at(conn: sqlite3.Connection, season: str, gw: int) -> HistState:
    """Assemble everything the model is allowed to know before gameweek `gw`."""
    att, dfn, ids = _team_strength(conn, season, gw)
    rates, meta, priors = _rates_upto(conn, season, gw, ids)
    ctx = pj.Context()
    ctx.att, ctx.dfn, ctx.priors = att, dfn, priors
    ctx.strength_source = "historical_results"
    # A team's typical fixture, used to express one fixture as easier or harder.
    base: dict[int, list[float]] = {}
    for (tid, is_home), mult in att.items():
        base.setdefault(tid, []).append(mult * LEAGUE_GOALS)
    ctx.team_base_lambda = {tid: sum(v) / len(v) for tid, v in base.items()}
    return HistState(season=season, upto_gw=gw, ctx=ctx, rates=rates,
                     meta=meta, team_ids=ids)


# --- scoring one gameweek ---------------------------------------------------

def project_gw_historical(conn: sqlite3.Connection, st: HistState, gw: int) -> dict:
    """Project every player who had a fixture in `gw`, using only prior data.

    The fixture list itself is legitimately known in advance, so reading who
    played whom is not look-ahead — only the outcomes would be.
    """
    rows = conn.execute(
        """SELECT h.element, h.opponent_team, h.was_home, h.team_name,
                  h.total_points, h.xp, h.value, h.minutes
             FROM hist_gw h WHERE h.season=? AND h.gw=?""",
        (st.season, gw)).fetchall()

    # `opponent_team` is FPL's numeric team id for that season, but team_name is
    # a string, so the two are joined through the shared fixture id.
    name_by_fplid = dict(conn.execute(
        """SELECT DISTINCT h2.opponent_team, h1.team_name
             FROM hist_gw h1 JOIN hist_gw h2
               ON h1.season=h2.season AND h1.fixture=h2.fixture
              AND h1.team_name != h2.team_name
            WHERE h1.season=? AND h1.gw=?""", (st.season, gw)).fetchall())

    out = {}
    for r in rows:
        el = r["element"]
        rt = st.rates.get(el)
        if rt is None:
            continue  # no prior data at all — a debutant the model cannot rate
        opp_name = name_by_fplid.get(r["opponent_team"])
        opp_tid = st.team_ids.get(opp_name, 0)
        my_tid = st.team_ids.get(r["team_name"], 0)
        rt.team_id = my_tid
        res = pj.project_player_fixture(st.ctx, rt, opp_tid, bool(r["was_home"]))
        m = st.meta.get(el, {})
        cur = out.setdefault(el, {"xpts": 0.0, "actual": 0.0, "fpl_xp": 0.0,
                                  "p_start": rt.start_rate, "value": r["value"] or 40,
                                  "ppg": m.get("ppg", 0.0), "form": m.get("form", 0.0),
                                  "minutes": 0, "n": 0})
        cur["xpts"] += res["xpts"]
        cur["actual"] += r["total_points"] or 0
        cur["fpl_xp"] += r["xp"] or 0.0
        cur["minutes"] += r["minutes"] or 0
        cur["n"] += 1
    return out


def evaluate(conn: sqlite3.Connection, season: str, from_gw: int | None = None,
             to_gw: int = 38, top_n: int = 20, progress=None) -> dict:
    """Walk the season, scoring the model against actuals and baselines."""
    from_gw = from_gw or (BURN_IN + 1)
    per_gw = []
    pooled = {k: [] for k in ("model", "actual", "price", "ppg", "form",
                              "model_play", "actual_play", "price_play",
                              "ppg_play", "form_play")}
    xp_pool = {"model": [], "actual": [], "fpl_xp": []}

    for gw in range(from_gw, to_gw + 1):
        st = state_at(conn, season, gw)
        proj = project_gw_historical(conn, st, gw)
        if len(proj) < 50:
            continue

        els = list(proj)
        model = [proj[e]["xpts"] for e in els]
        actual = [float(proj[e]["actual"]) for e in els]
        price = [proj[e]["value"] / 10.0 for e in els]
        ppg = [proj[e]["ppg"] for e in els]
        form = [proj[e]["form"] for e in els]
        play = [i for i, e in enumerate(els) if proj[e]["p_start"] >= 0.5]

        row = {
            "gw": gw, "n": len(els), "n_playable": len(play),
            "model_spearman": spearman(model, actual),
            "ppg_spearman": spearman(ppg, actual),
            "form_spearman": spearman(form, actual),
            "price_spearman": spearman(price, actual),
            "model_rmse": rmse(model, actual),
            "ppg_rmse": rmse(ppg, actual),
            "model_mae": mae(model, actual),
            "model_top_n": top_n_precision(model, actual, top_n),
            "ppg_top_n": top_n_precision(ppg, actual, top_n),
            "price_top_n": top_n_precision(price, actual, top_n),
        }

        # FPL's own xP is only present in some gameweeks of the archive, so it
        # is scored only where it actually exists rather than counting absent
        # values as zero — which would hand the model a win it did not earn.
        fpl_xp = [proj[e]["fpl_xp"] for e in els]
        if sum(1 for v in fpl_xp if v > 0) >= 0.5 * len(els):
            row["fplxp_spearman"] = spearman(fpl_xp, actual)
            row["fplxp_rmse"] = rmse(fpl_xp, actual)
            row["fplxp_top_n"] = top_n_precision(fpl_xp, actual, top_n)
            row["fplxp_available"] = True
            xp_pool["model"] += model; xp_pool["actual"] += actual
            xp_pool["fpl_xp"] += fpl_xp
        else:
            row["fplxp_available"] = False

        if len(play) >= 30:
            sub = lambda xs: [xs[i] for i in play]  # noqa: E731
            mp, ap, pp, gp, fp = (sub(model), sub(actual), sub(price), sub(ppg), sub(form))
            row.update({
                "model_spearman_play": spearman(mp, ap),
                "ppg_spearman_play": spearman(gp, ap),
                "form_spearman_play": spearman(fp, ap),
                "price_spearman_play": spearman(pp, ap),
                "model_rmse_play": rmse(mp, ap),
                "ppg_rmse_play": rmse(gp, ap),
            })
            pooled["model_play"] += mp; pooled["actual_play"] += ap
            pooled["price_play"] += pp; pooled["ppg_play"] += gp
            pooled["form_play"] += fp

        per_gw.append(row)
        pooled["model"] += model; pooled["actual"] += actual
        pooled["price"] += price; pooled["ppg"] += ppg; pooled["form"] += form
        if progress:
            progress(gw, row)

    def avg(key, rows=None):
        src = per_gw if rows is None else rows
        vals = [r[key] for r in src
                if key in r and not math.isnan(r.get(key, float("nan")))]
        return sum(vals) / len(vals) if vals else float("nan")

    # Comparing against FPL's xP is only fair on the gameweeks where it exists,
    # so the model is re-scored over exactly that subset rather than its own
    # full-season average.
    xp_rows = [r for r in per_gw if r.get("fplxp_available")]

    n_xp = sum(1 for r in per_gw if r.get("fplxp_available"))
    summary = {
        "season": season, "from_gw": from_gw, "to_gw": to_gw,
        "gameweeks_scored": len(per_gw),
        "all_players": {
            "n": len(pooled["model"]),
            "model_spearman": avg("model_spearman"),
            "ppg_spearman": avg("ppg_spearman"),
            "form_spearman": avg("form_spearman"),
            "price_spearman": avg("price_spearman"),
            "model_rmse": rmse(pooled["model"], pooled["actual"]),
            "ppg_rmse": rmse(pooled["ppg"], pooled["actual"]),
            "model_mae": mae(pooled["model"], pooled["actual"]),
            "model_top_n": avg("model_top_n"),
            "ppg_top_n": avg("ppg_top_n"),
            "price_top_n": avg("price_top_n"),
        },
        "likely_starters": {
            "n": len(pooled["model_play"]),
            "model_spearman": avg("model_spearman_play"),
            "ppg_spearman": avg("ppg_spearman_play"),
            "form_spearman": avg("form_spearman_play"),
            "price_spearman": avg("price_spearman_play"),
            "model_rmse": rmse(pooled["model_play"], pooled["actual_play"]),
            "ppg_rmse": rmse(pooled["ppg_play"], pooled["actual_play"]),
        },
        # Scored only on the gameweeks where the archive actually carries xP.
        "vs_fpl_xp": {
            "gameweeks_with_xp": n_xp,
            "n": len(xp_pool["model"]),
            "model_spearman": avg("model_spearman", xp_rows),
            "model_rmse": rmse(xp_pool["model"], xp_pool["actual"]),
            "model_top_n": avg("model_top_n", xp_rows),
            "fplxp_spearman": avg("fplxp_spearman", xp_rows),
            "fplxp_rmse": rmse(xp_pool["fpl_xp"], xp_pool["actual"]),
            "fplxp_top_n": avg("fplxp_top_n", xp_rows),
        } if n_xp else {"gameweeks_with_xp": 0,
                        "note": "archive carries no usable xP for this season"},
        "calibration": calibration(pooled["model"], pooled["actual"]),
        # Without these two, the single-gameweek numbers above are actively
        # misleading: most of that correlation is just telling players apart
        # from non-players, and the rest is chasing irreducible weekly noise.
        "did_not_play_share": (
            sum(1 for i, v in enumerate(pooled["actual"]) if v == 0) / len(pooled["actual"])
            if pooled["actual"] else float("nan")),
        "per_gw": per_gw,
    }
    return summary


def persistence_ceiling(conn: sqlite3.Connection, season: str,
                        min_minutes: int = 60) -> dict:
    """How much a starter's score in one gameweek predicts their next.

    This is the yardstick that makes single-gameweek numbers interpretable. FPL
    points in a single match are dominated by whether a player happened to
    score, which is close to a coin flip — so if actual-to-actual persistence is
    near zero, no model can post a high single-gameweek rank correlation and
    judging one against that metric is a category error.
    """
    a, b = [], []
    gws = [r[0] for r in conn.execute(
        "SELECT DISTINCT gw FROM hist_gw WHERE season=? ORDER BY gw", (season,))]
    for gw in gws[:-1]:
        cur = {r["element"]: r["total_points"] for r in conn.execute(
            """SELECT element,total_points FROM hist_gw
                WHERE season=? AND gw=? AND minutes>=?""", (season, gw, min_minutes))}
        nxt = {r["element"]: r["total_points"] for r in conn.execute(
            """SELECT element,total_points FROM hist_gw
                WHERE season=? AND gw=? AND minutes>=?""", (season, gw + 1, min_minutes))}
        for e in cur.keys() & nxt.keys():
            a.append(float(cur[e])); b.append(float(nxt[e]))
    return {"n": len(a), "spearman": spearman(a, b) if len(a) > 50 else float("nan"),
            "min_minutes": min_minutes}


def evaluate_horizon(conn: sqlite3.Connection, season: str, horizon: int = 6,
                     starts: tuple[int, ...] = (10, 16, 22, 28),
                     min_p_start: float = 0.5) -> dict:
    """Score the model the way the optimiser actually uses it.

    The optimiser maximises expected points summed over a rolling multi-gameweek
    horizon, so that is what has to be accurate — not any single week. Weekly
    noise largely averages out across six fixtures, which is precisely why a
    horizon exists in the first place.

    Projections are made once, from data available before the window opens, and
    then held fixed across it. No re-forecasting mid-window, because that would
    quietly leak later gameweeks into earlier ones.
    """
    model, actual, form, ppg = [], [], [], []
    for start in starts:
        st = state_at(conn, season, start)
        acc: dict[int, dict] = {}
        for g in range(start, start + horizon):
            proj = project_gw_historical(conn, st, g)
            for e, v in proj.items():
                d = acc.setdefault(e, {"m": 0.0, "a": 0.0, "f": v["form"], "p": v["ppg"]})
                d["m"] += v["xpts"]
                d["a"] += v["actual"]
        for e, d in acc.items():
            rt = st.rates.get(e)
            if rt and rt.start_rate >= min_p_start:
                model.append(d["m"]); actual.append(d["a"])
                form.append(d["f"]); ppg.append(d["p"])

    mean_actual = (sum(actual) / len(actual)) if actual else 0.0
    return {
        "horizon": horizon, "windows": list(starts), "n": len(model),
        "mean_actual_total": mean_actual,
        "model_spearman": spearman(model, actual) if len(model) > 30 else float("nan"),
        "form_spearman": spearman(form, actual) if len(form) > 30 else float("nan"),
        "ppg_spearman": spearman(ppg, actual) if len(ppg) > 30 else float("nan"),
        "model_rmse": rmse(model, actual),
        "model_mae": mae(model, actual),
        "model_top_n": top_n_precision(model, actual, 20),
        "form_top_n": top_n_precision(form, actual, 20),
    }


def calibration(pred: list[float], act: list[float], bins: int = 6) -> list[dict]:
    """Are players projected at 6 points actually averaging about 6?

    Systematic bias hides from correlation entirely — a model can rank players
    perfectly while being wrong about the level, which wrecks the transfer
    threshold and every hit decision built on it.
    """
    if not pred:
        return []
    lo, hi = min(pred), max(pred)
    if hi <= lo:
        return []
    width = (hi - lo) / bins
    out = []
    for b in range(bins):
        a, z = lo + b * width, lo + (b + 1) * width
        idx = [i for i in range(len(pred)) if (a <= pred[i] < z or (b == bins - 1 and pred[i] == z))]
        if len(idx) < 20:
            continue
        out.append({
            "range": f"{a:.1f}-{z:.1f}", "n": len(idx),
            "mean_predicted": sum(pred[i] for i in idx) / len(idx),
            "mean_actual": sum(act[i] for i in idx) / len(idx),
        })
    return out


def store_run(conn: sqlite3.Connection, summary: dict) -> int:
    slim = {k: v for k, v in summary.items() if k != "per_gw"}
    return conn.execute(
        """INSERT INTO backtest_run (season,model_version,from_gw,to_gw,metrics_json,created_at)
           VALUES (?,?,?,?,?,?)""",
        (summary["season"], pj.MODEL_VERSION, summary["from_gw"], summary["to_gw"],
         json.dumps(slim), datetime.now(timezone.utc).isoformat(timespec="seconds"))
    ).lastrowid
