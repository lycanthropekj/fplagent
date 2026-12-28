"""Per-player, per-gameweek expected points.

Everything downstream (optimiser, captaincy, chip timing) is only as good as
this file, so the modelling choices are spelled out rather than buried.

Structure — for each fixture a player's team plays in a gameweek:

    xPts = appearance + goals + assists + clean_sheet + concede_penalty
           + defcon + saves + bonus + cards

Three things are worth knowing before trusting the numbers:

1. **Rates are shrunk, not raw.** A player with 300 minutes who scored twice is
   not a 0.6 xG/90 striker. Every rate is pulled toward a positional prior with
   weight K (in 90s), so small samples regress hard. Recent seasons are
   weighted more than old ones.

2. **DefCon is a threshold, not an average.** `defensive_contribution` is a
   count of actions (DEF: CBI+tackles; MID/FWD: +recoveries). Points are 2 iff
   the per-match count clears 10 (DEF) or 12 (MID/FWD). A defender averaging
   9.1/90 is not "just short" every week — he clears it maybe 40% of the time.
   So we model the per-match count as Poisson and integrate the tail.

3. **Pre-season minutes are the weak link.** With no current-season data, who
   starts is a judgement the model cannot make well. `p_start` leans on last
   season's start rate and on price (FPL prices starters up), and it is the
   number a human should override first. The agent surfaces it explicitly.
"""
from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone

MODEL_VERSION = "v1"

GKP, DEF, MID, FWD = 1, 2, 3, 4
POS_NAME = {GKP: "GKP", DEF: "DEF", MID: "MID", FWD: "FWD"}

GOAL_PTS = {GKP: 10, DEF: 6, MID: 5, FWD: 4}   # GK goals are 10 in the current rules
CS_PTS = {GKP: 4, DEF: 4, MID: 1, FWD: 0}
ASSIST_PTS = 3
DEFCON_PTS = 2
DEFCON_THRESHOLD = {DEF: 10, MID: 12, FWD: 12}  # GKs are not eligible

# League baselines. PL long-run averages; used to convert team strength ratings
# into an expected-goals number per fixture.
LEAGUE_HOME_GOALS = 1.55
LEAGUE_AWAY_GOALS = 1.25

# Shrinkage weight, in units of 90 minutes. A player needs ~K full matches
# before their own rate outweighs the positional prior.
K_SHRINK = 10.0

# How much each past season counts toward the current estimate.
SEASON_WEIGHTS = {0: 1.0, 1: 0.45, 2: 0.20}  # 0 = most recent

# Fraction of a start that survives to the 60-minute mark.
P60_GIVEN_START = 0.82
SUB_MINUTES = 18.0
START_MINUTES = 84.0


def poisson_sf(k: int, lam: float) -> float:
    """P(X >= k) for X ~ Poisson(lam). Exact sum, no scipy needed."""
    if lam <= 0:
        return 0.0
    if k <= 0:
        return 1.0
    # P(X <= k-1)
    term = math.exp(-lam)
    cdf = term
    for i in range(1, k):
        term *= lam / i
        cdf += term
    return max(0.0, min(1.0, 1.0 - cdf))


@dataclass
class Rates:
    """Shrunk per-90 rates for one player."""
    player_id: int
    position: int
    team_id: int
    price: int
    xg90: float = 0.0
    xa90: float = 0.0
    defcon90: float = 0.0
    saves90: float = 0.0
    bonus90: float = 0.0
    yellow90: float = 0.0
    start_rate: float = 0.0      # starts / team matches available
    weighted_90s: float = 0.0    # evidence behind the rates
    has_history: bool = False


@dataclass
class Context:
    teams: dict = field(default_factory=dict)
    players: dict = field(default_factory=dict)
    rates: dict = field(default_factory=dict)
    fixtures_by_gw: dict = field(default_factory=dict)
    priors: dict = field(default_factory=dict)
    team_base_lambda: dict = field(default_factory=dict)
    # att[(team, is_home)] and dfn[(team, is_home)] are multipliers around 1.0.
    att: dict = field(default_factory=dict)
    dfn: dict = field(default_factory=dict)
    strength_source: str = "none"


# --- rate estimation --------------------------------------------------------

def _season_order(seasons: list[str]) -> list[str]:
    """Most recent first. Season names sort lexically ('2025/26' > '2024/25')."""
    return sorted(seasons, reverse=True)


def _positional_priors(conn: sqlite3.Connection) -> dict:
    """League-average per-90 rates by position, from players with real minutes.

    Computed from the data rather than hardcoded so the priors track rule
    changes (DefCon arriving, for instance) instead of drifting stale.
    """
    priors: dict[int, dict[str, float]] = {}
    rows = conn.execute(
        """SELECT p.position AS pos,
                  SUM(s.minutes)                    AS mins,
                  SUM(s.expected_goals)             AS xg,
                  SUM(s.expected_assists)           AS xa,
                  SUM(s.defensive_contribution)     AS dc,
                  SUM(s.saves)                      AS sv,
                  SUM(s.bonus)                      AS bn,
                  SUM(s.yellow_cards)               AS yc
             FROM player_season s
             JOIN player p ON p.code = s.player_code
            WHERE s.season_name = (SELECT MAX(season_name) FROM player_season)
              AND s.minutes >= 450
            GROUP BY p.position"""
    ).fetchall()
    for r in rows:
        n90 = max(1.0, (r["mins"] or 0) / 90.0)
        priors[r["pos"]] = {
            "xg90": (r["xg"] or 0) / n90,
            "xa90": (r["xa"] or 0) / n90,
            "defcon90": (r["dc"] or 0) / n90,
            "saves90": (r["sv"] or 0) / n90,
            "bonus90": (r["bn"] or 0) / n90,
            "yellow90": (r["yc"] or 0) / n90,
        }
    # Any position with no qualifying rows gets zeros rather than a KeyError.
    for pos in (GKP, DEF, MID, FWD):
        priors.setdefault(pos, {k: 0.0 for k in
                                ("xg90", "xa90", "defcon90", "saves90", "bonus90", "yellow90")})
    return priors


def estimate_rates(conn: sqlite3.Connection, priors: dict) -> dict[int, Rates]:
    """Shrunk per-90 rates for every player in the game."""
    players = conn.execute("SELECT * FROM player").fetchall()
    hist: dict[int, list[sqlite3.Row]] = {}
    for row in conn.execute("SELECT * FROM player_season"):
        hist.setdefault(row["player_code"], []).append(row)

    out: dict[int, Rates] = {}
    for p in players:
        pos = p["position"]
        pri = priors[pos]
        rows = hist.get(p["code"], [])
        by_season = {r["season_name"]: r for r in rows}
        order = _season_order(list(by_season.keys()))

        w_mins = 0.0
        acc = {"xg": 0.0, "xa": 0.0, "dc": 0.0, "sv": 0.0, "bn": 0.0, "yc": 0.0}
        starts = mins_total = 0.0
        for idx, season in enumerate(order[:3]):
            w = SEASON_WEIGHTS.get(idx, 0.0)
            if w <= 0:
                continue
            r = by_season[season]
            m = (r["minutes"] or 0)
            if m <= 0:
                continue
            w_mins += w * m
            acc["xg"] += w * (r["expected_goals"] or 0.0)
            acc["xa"] += w * (r["expected_assists"] or 0.0)
            acc["dc"] += w * (r["defensive_contribution"] or 0.0)
            acc["sv"] += w * (r["saves"] or 0)
            acc["bn"] += w * (r["bonus"] or 0)
            acc["yc"] += w * (r["yellow_cards"] or 0)
            if idx == 0:
                starts = (r["starts"] or 0)
                mins_total = m

        n90 = w_mins / 90.0

        def shrink(total: float, prior: float) -> float:
            return (total + K_SHRINK * prior) / (n90 + K_SHRINK)

        r = Rates(
            player_id=p["id"], position=pos, team_id=p["team_id"], price=p["now_cost"],
            xg90=shrink(acc["xg"], pri["xg90"]),
            xa90=shrink(acc["xa"], pri["xa90"]),
            defcon90=shrink(acc["dc"], pri["defcon90"]),
            saves90=shrink(acc["sv"], pri["saves90"]),
            bonus90=shrink(acc["bn"], pri["bonus90"]),
            yellow90=shrink(acc["yc"], pri["yellow90"]),
            weighted_90s=n90,
            has_history=n90 > 0,
        )
        r.start_rate = _start_rate(p, starts, mins_total)
        out[p["id"]] = r
    return out


def _start_rate(p: sqlite3.Row, starts: float, mins: float) -> float:
    """P(starts a given match), pre-season.

    Two signals: last season's start rate, and price. FPL prices reflect
    expected role — a £4.0m player is a bench body, a £7.0m one is a nailed
    starter — which is the only signal available for the ~40% of the player
    pool with no Premier League history at all.
    """
    price = p["now_cost"] / 10.0
    pos = p["position"]
    # Price-implied start probability, calibrated loosely to each position's
    # price band. Deliberately conservative: it saturates below 1.0 because no
    # player is truly nailed.
    floor_price = {GKP: 4.0, DEF: 4.0, MID: 4.5, FWD: 4.5}[pos]
    span = {GKP: 1.5, DEF: 2.5, MID: 5.0, FWD: 6.0}[pos]
    price_p = 0.25 + 0.60 * min(1.0, max(0.0, (price - floor_price) / span))

    if starts > 0 and mins > 0:
        hist_p = min(1.0, starts / 38.0)
        # Blend, favouring observed history but never fully trusting last season
        # to describe this season's pecking order.
        p_start = 0.65 * hist_p + 0.35 * price_p
    else:
        p_start = price_p

    # Availability overrides everything.
    status = (p["status"] or "a")
    chance = p["chance_next"]
    if status in ("i", "s", "u", "n"):       # injured, suspended, unavailable
        return 0.0
    if chance is not None:
        p_start *= (chance / 100.0)
    elif status == "d":                        # doubtful, no percentage given
        p_start *= 0.5
    return max(0.0, min(0.97, p_start))


# --- fixture strength -------------------------------------------------------

def _strength_from_ratings(teams: dict) -> tuple[dict, dict] | None:
    """Multipliers from FPL's own attack/defence ratings.

    Returns None when FPL has not published them — they sit at 0 through
    pre-season and are only filled in near the opening weekend.
    """
    vals = [t.get("strength_attack_home") or 0 for t in teams.values()]
    if not any(vals):
        return None

    def mean(key: str) -> float:
        xs = [t.get(key) or 0 for t in teams.values()]
        return (sum(xs) / len(xs)) if xs and any(xs) else 1.0

    m_ah, m_aa = mean("strength_attack_home"), mean("strength_attack_away")
    m_dh, m_da = mean("strength_defence_home"), mean("strength_defence_away")
    att, dfn = {}, {}
    for tid, t in teams.items():
        att[(tid, True)] = (t.get("strength_attack_home") or m_ah) / m_ah
        att[(tid, False)] = (t.get("strength_attack_away") or m_aa) / m_aa
        dfn[(tid, True)] = (t.get("strength_defence_home") or m_dh) / m_dh
        dfn[(tid, False)] = (t.get("strength_defence_away") or m_da) / m_da
    return att, dfn


# How sharply a strength difference moves expected goals. 1.0 would make a
# team rated twice as strong score twice as much, which overstates it.
FDR_GAMMA = 0.85


def _strength_from_fdr(teams: dict, fixtures: list[dict]) -> tuple[dict, dict]:
    """Fall back to Fixture Difficulty Rating, which FPL does publish pre-season.

    FDR is stated from each side's point of view: in `ARS v COV h2/a5`, Coventry
    face difficulty 5 because Arsenal are strong. So the difficulty an
    opponent is assigned *against* team T is a read on how good T is. Averaging
    that over T's fixtures gives a strength rating on FPL's own 1-5 scale.

    The limitation is honest: FDR is one overall number, so attack and defence
    move together. A high-scoring leaky side is modelled worse than a real
    attack/defence split would manage — which is why this is the fallback and
    `_strength_from_ratings` takes over as soon as FPL fills those fields in.
    """
    faced_home: dict[int, list[int]] = {tid: [] for tid in teams}
    faced_away: dict[int, list[int]] = {tid: [] for tid in teams}
    for f in fixtures:
        h, a = f["team_h"], f["team_a"]
        # Difficulty the away side is given == how strong the home side is.
        if f.get("team_a_difficulty") and h in faced_home:
            faced_home[h].append(f["team_a_difficulty"])
        if f.get("team_h_difficulty") and a in faced_away:
            faced_away[a].append(f["team_h_difficulty"])

    def avg(xs: list[int], default: float = 3.0) -> float:
        return (sum(xs) / len(xs)) if xs else default

    s_home = {tid: avg(faced_home[tid]) for tid in teams}
    s_away = {tid: avg(faced_away[tid]) for tid in teams}
    mean_h = avg(list(s_home.values())) or 3.0
    mean_a = avg(list(s_away.values())) or 3.0

    att, dfn = {}, {}
    for tid in teams:
        rel_h = (s_home[tid] / mean_h) ** FDR_GAMMA
        rel_a = (s_away[tid] / mean_a) ** FDR_GAMMA
        # Strong team -> scores more AND concedes less, so defence is the
        # reciprocal: a defence multiplier <1 suppresses the opponent.
        att[(tid, True)], att[(tid, False)] = rel_h, rel_a
        dfn[(tid, True)], dfn[(tid, False)] = 1.0 / rel_h, 1.0 / rel_a
    return att, dfn


def build_context(conn: sqlite3.Connection) -> Context:
    ctx = Context()
    ctx.teams = {r["id"]: dict(r) for r in conn.execute("SELECT * FROM team")}
    ctx.players = {r["id"]: dict(r) for r in conn.execute("SELECT * FROM player")}
    ctx.priors = _positional_priors(conn)
    ctx.rates = estimate_rates(conn, ctx.priors)

    for f in conn.execute("SELECT * FROM fixture WHERE gw IS NOT NULL ORDER BY gw"):
        ctx.fixtures_by_gw.setdefault(f["gw"], []).append(dict(f))
    all_fixtures = [f for fs in ctx.fixtures_by_gw.values() for f in fs]

    rated = _strength_from_ratings(ctx.teams)
    if rated:
        ctx.att, ctx.dfn = rated
        ctx.strength_source = "fpl_ratings"
    else:
        ctx.att, ctx.dfn = _strength_from_fdr(ctx.teams, all_fixtures)
        ctx.strength_source = "fdr"

    # A team's average expected goals across its whole season, used to express
    # a single fixture as "easier or harder than this team's typical match".
    for tid in ctx.teams:
        tot = cnt = 0.0
        for fixtures in ctx.fixtures_by_gw.values():
            for f in fixtures:
                if f["team_h"] == tid:
                    tot += expected_goals(ctx, tid, f["team_a"], True); cnt += 1
                elif f["team_a"] == tid:
                    tot += expected_goals(ctx, tid, f["team_h"], False); cnt += 1
        ctx.team_base_lambda[tid] = (tot / cnt) if cnt else LEAGUE_HOME_GOALS
    return ctx


def expected_goals(ctx: Context, team_id: int, opp_id: int, is_home: bool) -> float:
    """Expected goals for `team_id` at home/away against `opp_id`."""
    base = LEAGUE_HOME_GOALS if is_home else LEAGUE_AWAY_GOALS
    att = ctx.att.get((team_id, is_home), 1.0)
    # The opponent defends in the opposite venue to our attack.
    dfn = ctx.dfn.get((opp_id, not is_home), 1.0)
    return max(0.15, base * att * dfn)


# --- the model ---------------------------------------------------------------

def project_player_fixture(ctx: Context, r: Rates, opp_id: int, is_home: bool) -> dict:
    """Expected points for one player in one fixture."""
    pos = r.position
    p_start = r.start_rate
    p_sub = max(0.0, (1.0 - p_start) * 0.25 if p_start > 0 else 0.0)
    p_play = min(1.0, p_start + p_sub)
    p_60 = p_start * P60_GIVEN_START
    xmins = p_start * START_MINUTES + p_sub * SUB_MINUTES
    share = xmins / 90.0

    # Appearance: 1 pt for playing, 2 for 60+.
    pts_app = p_play * 1.0 + p_60 * 1.0

    # Attacking output, scaled by how this fixture compares with the team's norm.
    lam_for = expected_goals(ctx, r.team_id, opp_id, is_home)
    base_for = ctx.team_base_lambda.get(r.team_id, lam_for) or lam_for
    att_mult = lam_for / base_for if base_for else 1.0

    xg = r.xg90 * share * att_mult
    xa = r.xa90 * share * att_mult
    pts_goals = xg * GOAL_PTS[pos]
    pts_assists = xa * ASSIST_PTS

    # Clean sheet — only paid if the player reaches 60 minutes.
    lam_against = expected_goals(ctx, opp_id, r.team_id, not is_home)
    p_cs = math.exp(-lam_against)
    pts_cs = p_60 * p_cs * CS_PTS[pos]

    # Goals conceded: -1 per 2, for GK and DEF only.
    pts_conceded = 0.0
    if pos in (GKP, DEF):
        pts_conceded = -0.5 * lam_against * share

    # Defensive contribution: a per-match threshold, so integrate the tail.
    pts_defcon = 0.0
    xdefcon = 0.0
    if pos in DEFCON_THRESHOLD:
        lam_dc = r.defcon90 * share
        xdefcon = lam_dc
        # Conditional on actually playing; a benched player cannot rack up actions.
        pts_defcon = p_play * poisson_sf(DEFCON_THRESHOLD[pos], lam_dc) * DEFCON_PTS

    # Saves: 1 pt per 3, scaled by how much shooting this opponent generates.
    pts_saves = 0.0
    xsaves = 0.0
    if pos == GKP:
        opp_mult = lam_against / max(1e-9, LEAGUE_HOME_GOALS)
        xsaves = r.saves90 * share * opp_mult
        pts_saves = xsaves / 3.0

    pts_bonus = r.bonus90 * share
    pts_cards = -1.0 * r.yellow90 * share

    total = (pts_app + pts_goals + pts_assists + pts_cs + pts_conceded
             + pts_defcon + pts_saves + pts_bonus + pts_cards)

    return {
        "xpts": total, "p_start": p_start, "xmins": xmins,
        "xgoals": xg, "xassists": xa, "p_cs": p_cs,
        "xdefcon": xdefcon, "xbonus": pts_bonus, "xsaves": xsaves,
    }


def project_gw(ctx: Context, gw: int) -> dict[int, dict]:
    """Expected points for every player in a gameweek.

    Handles blanks (team has no fixture -> 0) and doubles (two fixtures -> both
    are summed), which is what makes chip planning possible later.
    """
    fixtures = ctx.fixtures_by_gw.get(gw, [])
    per_team: dict[int, list[tuple[int, bool]]] = {}
    for f in fixtures:
        per_team.setdefault(f["team_h"], []).append((f["team_a"], True))
        per_team.setdefault(f["team_a"], []).append((f["team_h"], False))

    out: dict[int, dict] = {}
    for pid, r in ctx.rates.items():
        games = per_team.get(r.team_id, [])
        if not games:
            out[pid] = {"xpts": 0.0, "p_start": r.start_rate, "xmins": 0.0, "xgoals": 0.0,
                        "xassists": 0.0, "p_cs": 0.0, "xdefcon": 0.0, "xbonus": 0.0,
                        "xsaves": 0.0, "n_fixtures": 0}
            continue
        agg = {"xpts": 0.0, "xgoals": 0.0, "xassists": 0.0, "xdefcon": 0.0,
               "xbonus": 0.0, "xsaves": 0.0, "xmins": 0.0}
        p_cs_best = 0.0
        for opp_id, is_home in games:
            res = project_player_fixture(ctx, r, opp_id, is_home)
            for k in agg:
                agg[k] += res[k]
            p_cs_best = max(p_cs_best, res["p_cs"])
        agg.update({"p_start": r.start_rate, "p_cs": p_cs_best, "n_fixtures": len(games)})
        out[pid] = agg
    return out


def store_projections(conn: sqlite3.Connection, gw: int, proj: dict[int, dict]) -> int:
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = [(pid, gw, MODEL_VERSION, v["xpts"], v["p_start"], v["xmins"], v["xgoals"],
             v["xassists"], v["p_cs"], v["xdefcon"], v["xbonus"], v["xsaves"], ts)
            for pid, v in proj.items()]
    conn.executemany(
        """INSERT INTO projection
           (player_id,gw,model_version,xpts,p_start,xmins,xgoals,xassists,p_cs,
            xdefcon,xbonus,xsaves,computed_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(player_id,gw,model_version) DO UPDATE SET
             xpts=excluded.xpts, p_start=excluded.p_start, xmins=excluded.xmins,
             xgoals=excluded.xgoals, xassists=excluded.xassists, p_cs=excluded.p_cs,
             xdefcon=excluded.xdefcon, xbonus=excluded.xbonus, xsaves=excluded.xsaves,
             computed_at=excluded.computed_at""",
        rows,
    )
    return len(rows)
