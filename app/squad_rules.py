"""The FPL squad rules, in one place, on the server.

These were originally duplicated in the squad builder's JavaScript, which meant
they could not be covered by the test suite — and a bug promptly hid there: the
"most you can spend next" figure counted players already in the squad and so
reported a budget that did not exist. Logic the tests cannot reach is logic that
drifts, so it lives here now and the browser asks rather than computes.

The rules:

  £100.0m budget in Gameweek 1 only — from GW2 it is whatever this manager's
  squad sells for plus their bank, which differs from everyone else's
  15 players: 2 GKP, 5 DEF, 5 MID, 3 FWD
  at most 3 from any one club

The subtle one is affordability. "£16m remaining" does not mean you can spend
£16m, because the slots still empty have to be filled too. What you can actually
spend now is the budget minus the cheapest legal way to fill everything else —
and "legal" has to respect the club limit while doing it, or the cheapest
completion it finds may not be a squad you are allowed to own.
"""
from __future__ import annotations

from dataclasses import dataclass, field

GKP, DEF, MID, FWD = 1, 2, 3, 4
POS_NAME = {GKP: "GKP", DEF: "DEF", MID: "MID", FWD: "FWD"}

BUDGET = 1000            # tenths of a million
SQUAD_SIZE = 15
QUOTA = {GKP: 2, DEF: 5, MID: 5, FWD: 3}
MAX_PER_CLUB = 3

INFEASIBLE = float("inf")


@dataclass
class Player:
    id: int
    position: int
    team: str
    cost: int                  # today's listed price — what a new signing costs
    effective: int | None = None
    """What including this player really costs against the budget.

    For someone already in the squad it is their *selling* value, because the
    money is only notional until they are sold — keeping them costs the sale you
    forgo, not their listed price. For anyone else it is the listed price.

    This is what stops a price rise flagging a squad you already own as over
    budget: hold fifteen players through a rise and their listed total can
    exceed what you could re-buy them for, which is normal and not a problem.
    """

    def budget_cost(self) -> int:
        return self.cost if self.effective is None else self.effective


@dataclass
class State:
    counts: dict = field(default_factory=lambda: {GKP: 0, DEF: 0, MID: 0, FWD: 0})
    spend: int = 0
    clubs: dict = field(default_factory=dict)
    size: int = 0


def state_of(players: dict, picked) -> State:
    st = State()
    for pid in picked:
        p = players.get(pid)
        if not p:
            continue
        st.counts[p.position] = st.counts.get(p.position, 0) + 1
        st.spend += p.budget_cost()
        st.clubs[p.team] = st.clubs.get(p.team, 0) + 1
        st.size += 1
    return st


def cheapest_by_position(players: dict) -> dict[int, list[Player]]:
    out: dict[int, list[Player]] = {GKP: [], DEF: [], MID: [], FWD: []}
    for p in players.values():
        out.setdefault(p.position, []).append(p)
    for pos in out:
        out[pos].sort(key=lambda x: x.budget_cost())
    return out


def min_cost_to_fill(players: dict, picked: set, *, cheapest: dict | None = None,
                     extra: Player | None = None) -> float:
    """Cheapest legal way to fill every slot still empty.

    `extra` pretends that player is already signed, which is how a candidate is
    tested before it is picked. Returns infinity when no legal completion exists
    — running out of eligible players at a club is a real way to get stuck.
    """
    cheapest = cheapest or cheapest_by_position(players)
    st = state_of(players, picked)
    need = {pos: QUOTA[pos] - st.counts.get(pos, 0) for pos in QUOTA}
    clubs = dict(st.clubs)

    if extra is not None:
        need[extra.position] -= 1
        clubs[extra.team] = clubs.get(extra.team, 0) + 1

    total = 0
    for pos, want in need.items():
        if want <= 0:
            continue
        used = dict(clubs)
        taken = 0
        for p in cheapest.get(pos, ()):
            if taken >= want:
                break
            if p.id in picked or (extra is not None and p.id == extra.id):
                continue
            # The club cap binds while completing, not just at the end.
            if used.get(p.team, 0) >= MAX_PER_CLUB:
                continue
            total += p.budget_cost()
            used[p.team] = used.get(p.team, 0) + 1
            taken += 1
        if taken < want:
            return INFEASIBLE
    return total


def blocked_reason(players: dict, picked: set, player: Player, *,
                   budget: int = BUDGET, cheapest: dict | None = None) -> str | None:
    """Why this player cannot be added right now, or None if they can.

    Returns None for a player already in the squad: they stay selectable so a
    click removes them. Callers deciding what is *addable* must filter those out
    themselves — forgetting to is exactly how the budget display went wrong.
    """
    if player.id in picked:
        return None
    st = state_of(players, picked)
    if st.size >= SQUAD_SIZE:
        return "squad full"
    if st.counts.get(player.position, 0) >= QUOTA[player.position]:
        return f"{POS_NAME[player.position]} full"
    if st.clubs.get(player.team, 0) >= MAX_PER_CLUB:
        return f"3 from {player.team} already"
    rest = min_cost_to_fill(players, picked, cheapest=cheapest, extra=player)
    if rest == INFEASIBLE:
        return "no legal squad from here"
    if st.spend + player.budget_cost() + rest > budget:
        return "too expensive"
    return None


def max_affordable_next(players: dict, picked: set, *, budget: int = BUDGET,
                        cheapest: dict | None = None) -> int | None:
    """The dearest player that can still be added. None when the squad is full."""
    st = state_of(players, picked)
    if st.size >= SQUAD_SIZE:
        return None
    cheapest = cheapest or cheapest_by_position(players)
    best = -1
    for p in players.values():
        if p.id in picked:
            continue            # already owned — not a candidate for the next pick
        if p.cost <= best:
            continue            # cannot raise the maximum, so skip the costly check
        if blocked_reason(players, picked, p, budget=budget, cheapest=cheapest):
            continue
        best = p.cost
    return best if best >= 0 else None


def can_swap(players: dict, picked: set, out_id: int, in_id: int, *,
             budget: int = BUDGET) -> str | None:
    """Why `in_id` cannot replace `out_id`, or None if the swap is legal.

    A full squad stays at fifteen, so the quota is already exact and a swap has
    to be same-position. The club cap is checked with the outgoing player
    already gone — otherwise swapping one Chelsea player for another looks
    illegal when it is perfectly fine.
    """
    out_p, in_p = players.get(out_id), players.get(in_id)
    if out_p is None or in_p is None:
        return "unknown player"
    if out_id not in picked:
        return "that player is not in your squad"
    if in_id in picked:
        return "already in your squad"
    if out_p.position != in_p.position:
        return (f"{POS_NAME[in_p.position]} cannot replace a "
                f"{POS_NAME[out_p.position]} — the squad needs "
                f"{QUOTA[out_p.position]} of them")

    st = state_of(players, picked)
    after = st.spend - out_p.budget_cost() + in_p.budget_cost()
    if after > budget:
        short = (after - budget) / 10
        return f"£{short:.1f}m short"

    clubs = dict(st.clubs)
    clubs[out_p.team] = clubs.get(out_p.team, 1) - 1
    if clubs.get(in_p.team, 0) >= MAX_PER_CLUB:
        return f"you would have 4 from {in_p.team} — max is {MAX_PER_CLUB}"
    return None


def swap_options(players: dict, picked: set, in_id: int, *,
                 budget: int = BUDGET) -> dict:
    """Who in the squad could make way for `in_id`.

    Returns the ids that work plus, for the rest, why not — so the interface can
    explain a refusal instead of just greying a row out.
    """
    allowed, blocked = [], {}
    for pid in picked:
        why = can_swap(players, picked, pid, in_id, budget=budget)
        if why is None:
            allowed.append(pid)
        else:
            blocked[pid] = why
    return {"incoming": in_id, "allowed": sorted(allowed), "blocked": blocked}


def problems(players: dict, picked, *, budget: int = BUDGET) -> list[str]:
    """Rule violations in a squad as it stands, phrased for a human."""
    out: list[str] = []
    st = state_of(players, picked)
    ids = list(picked)
    if len(set(ids)) != len(ids):
        out.append("squad contains duplicate players")
    for pos, need in QUOTA.items():
        got = st.counts.get(pos, 0)
        if got > need:
            out.append(f"too many {POS_NAME[pos]} ({got}/{need})")
    for club, n in sorted(st.clubs.items()):
        if n > MAX_PER_CLUB:
            out.append(f"{n} from {club} — max is {MAX_PER_CLUB}")
    if st.spend > budget:
        out.append(f"over budget by £{(st.spend - budget) / 10:.1f}m")
    return out


def check(players: dict, picked, *, budget: int = BUDGET,
          budget_source: str = "gw1 starting budget") -> dict:
    """Everything the squad builder needs to render, computed server-side."""
    picked = set(picked)
    cheapest = cheapest_by_position(players)
    st = state_of(players, picked)

    blocked: dict[int, str] = {}
    for p in players.values():
        if p.id in picked:
            continue
        why = blocked_reason(players, picked, p, budget=budget, cheapest=cheapest)
        if why:
            blocked[p.id] = why

    fill = min_cost_to_fill(players, picked, cheapest=cheapest)
    return {
        "size": st.size,
        "spend": st.spend,
        "budget": budget,
        "budget_source": budget_source,
        "remaining": budget - st.spend,
        "counts": {str(k): st.counts.get(k, 0) for k in QUOTA},
        "quota": {str(k): v for k, v in QUOTA.items()},
        "clubs": st.clubs,
        "min_cost_to_fill": None if fill == INFEASIBLE else fill,
        "max_next": max_affordable_next(players, picked, budget=budget, cheapest=cheapest),
        "blocked": blocked,
        "problems": problems(players, picked, budget=budget),
        "complete": st.size == SQUAD_SIZE and not problems(players, picked, budget=budget),
    }


def from_rows(rows, sell_values: dict | None = None) -> dict[int, Player]:
    """Build the player map. `sell_values` marks who is already owned.

    Anyone in `sell_values` is in the manager's squad, and counts against the
    budget at their selling value rather than their listed price.
    """
    sell = sell_values or {}
    out: dict[int, Player] = {}
    for r in rows:
        out[r["id"]] = Player(id=r["id"], position=r["position"],
                              team=r["team"], cost=r["now_cost"],
                              effective=sell.get(r["id"]))
    return out
