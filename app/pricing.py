"""Player prices move, so £100.0m is only ever true in Gameweek 1.

Two rules that the rest of the app has to respect from GW2 onward:

**You do not sell at the current price.** FPL takes half of any profit — the API
states this itself as `transfers_sell_on_fee = 0.5` with
`element_sell_at_purchase_price = False`. Buy at £5.0m, price rises to £5.3m,
and you get £5.1m back, not £5.3m: the £0.3m gain is halved to £0.15m and
rounded *down* to the nearest £0.1m. Losses, however, are taken in full — a
player who falls to £4.7m sells for £4.7m.

**So every manager's budget is different.** It is not £100.0m; it is the selling
value of the fifteen players they own plus whatever is in the bank. Two managers
owning identical squads can have different budgets, because the one who bought
early banked the rises. Treating everyone as having £100.0m would let the
optimiser propose transfers nobody can afford.

Purchase price is the input this needs, and FPL only exposes it through the
authenticated `/my-team/` endpoint, which would mean asking people for their FPL
password. It is not worth that, so purchase prices are tracked locally: when a
player first appears in someone's squad, the price that day is recorded. That is
exact for anyone who joins before the season starts, and an estimate for a squad
already in progress — `reconcile` measures the gap against FPL's own team value
so the error is visible rather than assumed away.
"""
from __future__ import annotations

# FPL keeps half of any gain when you sell. Confirmed against bootstrap-static
# game_settings.transfers_sell_on_fee.
SELL_ON_FEE = 0.5


def sell_value(purchase: int, current: int, fee: float = SELL_ON_FEE) -> int:
    """What a player sells for, in tenths of a million.

    Profits are shared with the game and rounded down; losses are all yours.
    """
    if current <= purchase:
        return current                       # full loss, no rounding involved
    gain = current - purchase
    kept = int(gain * (1.0 - fee))           # int() truncates, which is the rule
    return purchase + kept


def squad_sell_value(picks) -> int:
    """Total selling value of a squad.

    `picks` is an iterable of (purchase_cost, current_cost). A missing purchase
    price falls back to the current one, which yields no profit — deliberately
    conservative, since overstating a budget produces transfers that cannot be made.
    """
    total = 0
    for purchase, current in picks:
        p = purchase if purchase else current
        total += sell_value(p, current)
    return total


def budget_for_rebuild(picks, bank: int) -> int:
    """What a manager can spend rebuilding their whole squad — a wildcard.

    Everything currently owned is sold at its selling value, and the bank is
    added. This is the ceiling that replaces £100.0m from GW2 onward.
    """
    return squad_sell_value(picks) + bank


def reconcile(picks, bank: int, fpl_team_value: int | None,
              fpl_bank: int | None) -> dict:
    """Compare our computed budget against the figures FPL reports.

    FPL's `entry_history` gives the authoritative team value and bank for anyone
    who has linked a manager id. Where they disagree with our tracked purchase
    prices — normally because someone linked mid-season and we never saw what
    they paid — FPL wins, and the difference is surfaced instead of hidden.
    """
    ours = squad_sell_value(picks)
    out = {"computed_value": ours, "computed_bank": bank,
           "fpl_value": fpl_team_value, "fpl_bank": fpl_bank,
           "authoritative": "local", "delta": None}
    if fpl_team_value is None:
        return out
    out["delta"] = fpl_team_value - ours
    out["authoritative"] = "fpl"
    return out


def effective_budget(picks, bank: int, fpl_team_value: int | None = None,
                     fpl_bank: int | None = None, *, gw: int = 1,
                     starting_budget: int = 1000) -> tuple[int, str]:
    """The spending ceiling for this manager, and where the number came from.

    Gameweek 1 is the only time everyone starts level.
    """
    if not picks:
        return starting_budget, "gw1 starting budget"
    if fpl_team_value is not None:
        return fpl_team_value + (fpl_bank if fpl_bank is not None else bank), "fpl"
    return budget_for_rebuild(picks, bank), "tracked purchase prices"
