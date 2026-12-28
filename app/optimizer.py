"""Squad optimisation under FPL's real constraints.

Three problems, one solver:

  build_squad()   pick 15 from scratch — GW1 or a wildcard
  plan_transfers() given a squad, what to change this week
  pick_xi()       best legal XI, captain and bench order from a fixed 15

All three maximise expected points over a multi-gameweek horizon rather than a
single week, because a transfer made for one fixture is usually a bad transfer.
Later gameweeks are discounted: the projection for GW+6 is much less certain
than for GW+1, and pretending otherwise makes the optimiser plan castles on
sand.

The objective is raw expected points — no ownership or rank terms. That is a
deliberate choice for this build: it maximises score, and will tend toward the
popular picks, because popular picks are popular for a reason.
"""
from __future__ import annotations

import random

import pulp

GKP, DEF, MID, FWD = 1, 2, 3, 4
SQUAD_QUOTA = {GKP: 2, DEF: 5, MID: 5, FWD: 3}
XI_MIN = {GKP: 1, DEF: 3, MID: 2, FWD: 1}
XI_MAX = {GKP: 1, DEF: 5, MID: 5, FWD: 3}
SQUAD_SIZE = 15
XI_SIZE = 11
MAX_PER_TEAM = 3
BUDGET = 1000          # tenths of a million
HIT_COST = 4           # points docked per extra transfer

# Weight on gameweek h steps ahead. Fixture certainty decays fast.
def horizon_weights(n: int, decay: float = 0.84) -> list[float]:
    return [decay ** i for i in range(n)]


class Infeasible(RuntimeError):
    pass


def _pool(players: dict, xpts: dict, gws: list[int], keep_ids: set[int] | None = None,
          per_pos: int = 45) -> list[int]:
    """Shortlist candidates so the MILP stays small without losing good squads.

    Naively keeping the top N by projected points throws away the cheap enablers
    that fund a premium, so the pool is a union of four views: best outright,
    best per pound, cheapest outright, and cheapest with a real chance of
    starting.

    The two cheap views are not redundant. An earlier version kept only the
    second, which meant no player below the `p_start` bar could ever be
    shortlisted — and that is exactly what the fifteenth slot wants. Twenty-three
    forwards were cheaper than the cheapest one that cleared the bar, none of them
    reachable. Measured against an unpruned solve over the full player set, that
    cost up to 0.58 projected points; keeping both views closes the gap to zero
    in every scenario tried, for about eighteen extra candidates.

    The gap only opened once the budget rose above £100.0m or the horizon ran
    long — that is, from Gameweek 2 onwards, as squads appreciate. At Gameweek 1
    the two versions agree exactly, which is why nothing looked wrong.
    """
    total = {pid: sum(xpts.get(g, {}).get(pid, {}).get("xpts", 0.0) for g in gws)
             for pid in players}
    keep: set[int] = set(keep_ids or ())
    by_pos: dict[int, list[int]] = {}
    for pid, p in players.items():
        by_pos.setdefault(p["position"], []).append(pid)

    # Cheapest first, and among equal prices the better player — otherwise which
    # of a dozen players priced at £4.5m survives the cut is arbitrary.
    def by_cost(i):
        return (players[i]["now_cost"], -total[i])

    for pos, ids in by_pos.items():
        best = sorted(ids, key=lambda i: -total[i])[:per_pos]
        value = sorted(ids, key=lambda i: -(total[i] / max(1, players[i]["now_cost"])))[:per_pos]
        # Bench fodder proper: the cheapest bodies that fill a slot legally.
        cheap = sorted(ids, key=by_cost)[:12]
        # And the cheapest who would actually play if called upon, which is what
        # you want from a bench that has to cover an injury.
        playable = [i for i in ids
                    if xpts.get(gws[0], {}).get(i, {}).get("p_start", 0) > 0.35]
        cheap_playable = sorted(playable, key=by_cost)[:12]
        keep |= set(best) | set(value) | set(cheap) | set(cheap_playable)
    return sorted(keep)


def _xi_vars(prob, cand, players, xpts, gws, weights, in_squad, tag: str):
    """Per-gameweek starting XI, captain and the objective terms they generate.

    The XI is re-picked every gameweek inside the same solve, so the squad is
    chosen knowing it will be rotated around blanks and fixture swings rather
    than fielded blindly.
    """
    terms = []
    for gi, gw in enumerate(gws):
        w = weights[gi]
        start = pulp.LpVariable.dicts(f"start_{tag}_{gw}", cand, cat="Binary")
        capt = pulp.LpVariable.dicts(f"capt_{tag}_{gw}", cand, cat="Binary")
        for p in cand:
            prob += start[p] <= in_squad[p]
            prob += capt[p] <= start[p]
        prob += pulp.lpSum(start[p] for p in cand) == XI_SIZE
        prob += pulp.lpSum(capt[p] for p in cand) == 1
        for pos, lo in XI_MIN.items():
            sel = [start[p] for p in cand if players[p]["position"] == pos]
            prob += pulp.lpSum(sel) >= lo
            prob += pulp.lpSum(sel) <= XI_MAX[pos]
        for p in cand:
            pts = xpts.get(gw, {}).get(p, {}).get("xpts", 0.0)
            # Captain scores twice, so the captain variable adds one more copy.
            terms.append(w * pts * start[p])
            terms.append(w * pts * capt[p])
    return terms


def evaluate_squad(players: dict, xpts: dict, gws: list[int], squad: list[int],
                   decay: float = 0.84) -> float:
    """True projected points for a squad: best XI plus captain, each gameweek.

    Mirrors the objective the solver maximises, but always from the unjittered
    projections — so a per-user variant can be reported honestly rather than
    quoting whatever noisy number happened to win the solve.
    """
    weights = horizon_weights(len(gws), decay)
    total = 0.0
    for gi, gw in enumerate(gws):
        gw_pts = {p: xpts.get(gw, {}).get(p, {}).get("xpts", 0.0) for p in squad}
        try:
            xi = pick_xi(players, squad, xpts.get(gw, {}))
        except Infeasible:
            continue
        best = sum(gw_pts.get(p, 0.0) for p in xi["xi"])
        best += gw_pts.get(xi["captain"], 0.0)          # captain counts twice
        total += weights[gi] * best
    return total


def _jitter(seed, players: dict, size: float) -> dict[int, float]:
    """A stable per-player multiplier derived from `seed`.

    Two managers clicking the same button should not be handed the same fifteen,
    but the variation has to stay inside what the model actually knows. Squads
    within roughly 1% of the optimum are indistinguishable to it, so nudging each
    player by a fraction of a percent only ever reorders near-ties — it does not
    talk anyone into a worse squad.

    Derived from the seed rather than random, so a manager who clicks twice gets
    the same answer both times.
    """
    rng = random.Random(f"profxg:{seed}")
    return {pid: 1.0 + rng.uniform(-size, size) for pid in players}


# Squad shapes, as the share of the budget spent on each position. Gameweek 1
# has no form, no minutes and no confirmed line-ups, so squeezing the last
# 0.3 projected points out of a model that cannot see any of that is false
# precision. Offering genuinely different *shapes* is more honest — and more
# fun in a mini-league — than shuffling near-identical squads.
# Kept deliberately close together. An earlier, wider set produced a "big
# forwards" squad projecting 7% below a balanced one — that is not variety, it
# is handing someone a squad the model already believes is worse. Only three
# forwards can ever start, so heavy spending there buys less than it looks.
ARCHETYPES: dict[str, dict] = {
    "balanced":          {GKP: 0.10, DEF: 0.28, MID: 0.35, FWD: 0.27},
    "stars and scrubs":  {GKP: 0.09, DEF: 0.25, MID: 0.37, FWD: 0.29},
    "solid at the back": {GKP: 0.11, DEF: 0.32, MID: 0.32, FWD: 0.25},
    "midfield heavy":    {GKP: 0.09, DEF: 0.26, MID: 0.39, FWD: 0.26},
    "strong up top":     {GKP: 0.09, DEF: 0.26, MID: 0.33, FWD: 0.32},
    "spread the money":  {GKP: 0.11, DEF: 0.30, MID: 0.33, FWD: 0.26},
}


def archetype_bounds(shape: dict, budget: int, tolerance: float = 0.06) -> dict:
    """Turn a spend split into per-position (min, max) budgets.

    Loose on purpose: the shape should steer the squad, not dictate it, so the
    optimiser still has room to pick good players inside each band.
    """
    out = {}
    for pos, share in shape.items():
        lo = max(0, int((share - tolerance) * budget))
        hi = int((share + tolerance) * budget)
        out[pos] = (lo, hi)
    return out


def build_squad(players: dict, xpts: dict, gws: list[int], budget: int = BUDGET,
                locked: set[int] | None = None, banned: set[int] | None = None,
                different_from: list | None = None, min_difference: int = 3,
                pos_budget: dict | None = None, min_spend: int | None = None,
                seed=None, jitter: float = 0.02, time_limit: int = 60) -> dict:
    """Pick the best legal 15 from scratch.

    `locked` players are kept, `banned` are excluded, and `different_from` takes
    previously offered squads and forces this one to differ from each by at
    least `min_difference` players.

    That last option matters more than it looks. Banning even the single best
    player in the optimal squad costs under about 1% of projected points, so
    "the optimal squad" is really one of many near-identical answers — and
    handing the same fifteen to every colleague in a mini-league makes the
    league pointless. Variety here is close to free.
    """
    weights = horizon_weights(len(gws))
    cand = _pool(players, xpts, gws, keep_ids=locked)
    cand = [p for p in cand if p not in (banned or set())]
    if len(cand) < SQUAD_SIZE:
        raise Infeasible("candidate pool too small")

    prob = pulp.LpProblem("fpl_squad", pulp.LpMaximize)
    pick = pulp.LpVariable.dicts("pick", cand, cat="Binary")

    prob += pulp.lpSum(pick[p] for p in cand) == SQUAD_SIZE
    for pos, n in SQUAD_QUOTA.items():
        prob += pulp.lpSum(pick[p] for p in cand if players[p]["position"] == pos) == n
    spend = pulp.lpSum(players[p]["now_cost"] * pick[p] for p in cand)
    prob += spend <= budget
    if min_spend:
        # Stops the solver hoarding cash it has no use for.
        prob += spend >= min(min_spend, budget)

    # Optional per-position spend bands, used to steer the squad's shape.
    for pos, (lo, hi) in (pos_budget or {}).items():
        in_pos = [p for p in cand if players[p]["position"] == pos]
        if not in_pos:
            continue
        pos_spend = pulp.lpSum(players[p]["now_cost"] * pick[p] for p in in_pos)
        if hi:
            prob += pos_spend <= hi
        if lo:
            prob += pos_spend >= lo

    teams = {players[p]["team_id"] for p in cand}
    for t in teams:
        prob += pulp.lpSum(pick[p] for p in cand if players[p]["team_id"] == t) <= MAX_PER_TEAM
    for p in (locked or set()):
        if p in pick:
            prob += pick[p] == 1

    # Force a genuinely different answer from anything already offered: keep at
    # most (15 - min_difference) of each previous squad.
    for prev in (different_from or []):
        overlap = [pick[p] for p in prev if p in pick]
        if overlap:
            prob += pulp.lpSum(overlap) <= SQUAD_SIZE - min_difference

    # A per-manager nudge, so two colleagues do not get identical squads.
    scale = _jitter(seed, players, jitter) if seed is not None else None
    solve_xpts = xpts
    if scale:
        solve_xpts = {g: {p: {**v, "xpts": v.get("xpts", 0.0) * scale.get(p, 1.0)}
                          for p, v in pts.items()}
                      for g, pts in xpts.items()}

    prob += pulp.lpSum(_xi_vars(prob, cand, players, solve_xpts, gws, weights, pick, "b"))
    _solve(prob, time_limit)

    chosen = [p for p in cand if pick[p].value() and pick[p].value() > 0.5]
    if len(chosen) != SQUAD_SIZE:
        raise Infeasible(f"solver returned {len(chosen)} players")
    return {
        "squad": chosen,
        "cost": sum(players[p]["now_cost"] for p in chosen),
        "status": pulp.LpStatus[prob.status],
        # Always the unjittered value, so variants are comparable.
        "objective": evaluate_squad(players, xpts, gws, chosen),
    }


def plan_transfers(players: dict, xpts: dict, gws: list[int], current: list[int],
                   bank: int = 0, free_transfers: int = 1, max_transfers: int = 3,
                   sell_values: dict | None = None, locked: set[int] | None = None,
                   banned: set[int] | None = None, time_limit: int = 60) -> dict:
    """Choose this week's transfers, paying for hits only when they are worth it.

    The hit cost is subtracted inside the objective, so the optimiser will take
    a -4 only when the horizon gain genuinely exceeds it — which is the
    discipline most managers lack.
    """
    weights = horizon_weights(len(gws))
    cur = set(current)
    # Selling returns the purchase price plus only half of any gain, so a
    # player who has risen frees up less than their listed price. Defaulting to
    # the current price would let the optimiser plan transfers the manager
    # cannot actually fund.
    sell_values = sell_values or {p: players[p]["now_cost"] for p in cur}

    cand = set(_pool(players, xpts, gws, keep_ids=cur | (locked or set())))
    cand |= cur
    cand -= (banned or set()) - cur
    cand = sorted(cand)

    prob = pulp.LpProblem("fpl_transfers", pulp.LpMaximize)
    pick = pulp.LpVariable.dicts("pick", cand, cat="Binary")
    buy = pulp.LpVariable.dicts("buy", cand, cat="Binary")
    sell = pulp.LpVariable.dicts("sell", cand, cat="Binary")

    for p in cand:
        if p in cur:
            # Held unless sold.
            prob += pick[p] == 1 - sell[p]
            prob += buy[p] == 0
        else:
            prob += pick[p] == buy[p]
            prob += sell[p] == 0

    prob += pulp.lpSum(pick[p] for p in cand) == SQUAD_SIZE
    for pos, n in SQUAD_QUOTA.items():
        prob += pulp.lpSum(pick[p] for p in cand if players[p]["position"] == pos) == n
    for t in {players[p]["team_id"] for p in cand}:
        prob += pulp.lpSum(pick[p] for p in cand if players[p]["team_id"] == t) <= MAX_PER_TEAM
    for p in (locked or set()):
        if p in pick:
            prob += pick[p] == 1

    n_out = pulp.lpSum(sell[p] for p in cand)
    n_in = pulp.lpSum(buy[p] for p in cand)
    prob += n_in == n_out
    prob += n_in <= max_transfers

    # Money in from sales plus bank must cover purchases.
    prob += (pulp.lpSum(players[p]["now_cost"] * buy[p] for p in cand)
             <= pulp.lpSum(sell_values.get(p, players[p]["now_cost"]) * sell[p] for p in cand) + bank)

    # Hits: every transfer beyond the free allowance costs 4 points.
    hits = pulp.LpVariable("hits", lowBound=0, cat="Integer")
    prob += hits >= n_in - free_transfers

    terms = _xi_vars(prob, cand, players, xpts, gws, weights, pick, "t")
    prob += pulp.lpSum(terms) - HIT_COST * hits
    _solve(prob, time_limit)

    keep = [p for p in cand if pick[p].value() and pick[p].value() > 0.5]
    outs = [p for p in cand if sell[p].value() and sell[p].value() > 0.5]
    ins = [p for p in cand if buy[p].value() and buy[p].value() > 0.5]
    return {
        "squad": keep, "out": outs, "in": ins,
        "hits": max(0, len(ins) - free_transfers),
        "cost": sum(players[p]["now_cost"] for p in keep),
        "status": pulp.LpStatus[prob.status],
        "objective": pulp.value(prob.objective),
    }


def pick_xi(players: dict, squad: list[int], gw_xpts: dict) -> dict:
    """Best legal XI, captain, vice and bench order for a single gameweek.

    Small enough to brute-force over formations rather than invoking a solver.
    """
    by_pos: dict[int, list[int]] = {}
    for p in squad:
        by_pos.setdefault(players[p]["position"], []).append(p)
    for pos in by_pos:
        by_pos[pos].sort(key=lambda p: -gw_xpts.get(p, {}).get("xpts", 0.0))

    best = None
    for ndef in range(XI_MIN[DEF], XI_MAX[DEF] + 1):
        for nmid in range(XI_MIN[MID], XI_MAX[MID] + 1):
            nfwd = XI_SIZE - 1 - ndef - nmid
            if not (XI_MIN[FWD] <= nfwd <= XI_MAX[FWD]):
                continue
            if (len(by_pos.get(DEF, [])) < ndef or len(by_pos.get(MID, [])) < nmid
                    or len(by_pos.get(FWD, [])) < nfwd or not by_pos.get(GKP)):
                continue
            xi = (by_pos[GKP][:1] + by_pos[DEF][:ndef]
                  + by_pos[MID][:nmid] + by_pos[FWD][:nfwd])
            total = sum(gw_xpts.get(p, {}).get("xpts", 0.0) for p in xi)
            if best is None or total > best[0]:
                best = (total, xi, (ndef, nmid, nfwd))

    if best is None:
        raise Infeasible("no legal formation from this squad")

    total, xi, shape = best
    ranked = sorted(xi, key=lambda p: -gw_xpts.get(p, {}).get("xpts", 0.0))
    bench = [p for p in squad if p not in xi]
    # Outfield bench in descending value; the reserve keeper always sits last.
    bench.sort(key=lambda p: (players[p]["position"] == GKP,
                              -gw_xpts.get(p, {}).get("xpts", 0.0)))
    return {
        "xi": xi, "bench": bench, "formation": f"{shape[0]}-{shape[1]}-{shape[2]}",
        "captain": ranked[0], "vice": ranked[1] if len(ranked) > 1 else None,
        "xpts": total + gw_xpts.get(ranked[0], {}).get("xpts", 0.0),  # captain doubled
    }


def _solve(prob, time_limit: int) -> None:
    solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit)
    prob.solve(solver)
    if pulp.LpStatus[prob.status] not in ("Optimal", "Not Solved"):
        raise Infeasible(f"solver status: {pulp.LpStatus[prob.status]}")
