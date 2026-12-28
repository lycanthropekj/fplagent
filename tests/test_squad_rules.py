"""Tests for the squad rules.

This module exists because the rules used to live in the builder's JavaScript,
where the test suite could not reach them — and a bug hid there: the "most you
can spend next" figure counted players already in the squad, reporting £15.5m
when only £4.0m was actually spendable. That case is `test_max_next_excludes_
players_already_owned` below.

Affordability is the interesting property. Nothing here raises when it goes
wrong; you simply get a number that is too generous, build an illegal squad,
and find out at save time.
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import squad_rules as sr


def make_players(spec) -> dict[int, sr.Player]:
    """spec: list of (position, team, cost_in_tenths)."""
    return {i + 1: sr.Player(id=i + 1, position=pos, team=team, cost=cost)
            for i, (pos, team, cost) in enumerate(spec)}


def league(n_clubs: int = 8, cheap: int = 40, dear: int = 130) -> dict[int, sr.Player]:
    """A pool with enough cheap depth everywhere to complete a legal squad."""
    spec = []
    for club in range(n_clubs):
        t = f"T{club}"
        for pos in (sr.GKP, sr.DEF, sr.MID, sr.FWD):
            spec.append((pos, t, cheap))
            spec.append((pos, t, cheap + 5))
            spec.append((pos, t, dear))
    return make_players(spec)


def ids_where(players, **kw):
    out = []
    for p in players.values():
        if all(getattr(p, k) == v for k, v in kw.items()):
            out.append(p.id)
    return out


# --- basic state ------------------------------------------------------------

def test_state_counts_positions_spend_and_clubs():
    players = make_players([(sr.DEF, "A", 50), (sr.DEF, "A", 60), (sr.MID, "B", 70)])
    st = sr.state_of(players, {1, 2, 3})
    assert st.size == 3 and st.spend == 180
    assert st.counts[sr.DEF] == 2 and st.counts[sr.MID] == 1
    assert st.clubs == {"A": 2, "B": 1}


# --- the club limit ---------------------------------------------------------

def test_fourth_player_from_a_club_is_blocked():
    players = league()
    a = ids_where(players, team="T0", position=sr.DEF)[:2] + ids_where(players, team="T0", position=sr.MID)[:1]
    picked = set(a)
    fourth = next(p for p in players.values() if p.team == "T0" and p.id not in picked)
    assert sr.blocked_reason(players, picked, fourth) == "3 from T0 already"


def test_club_limit_binds_while_completing_the_squad():
    """A completion that needs a 4th player from one club is not a completion.

    Ignoring the cap while costing out the remaining slots produces a cheapest
    fill that is illegal, which makes expensive picks look affordable when they
    are not.
    """
    # Only club A has cheap defenders, so filling 5 DEF cheaply would need 5 of
    # them — but only 3 are allowed, forcing two of club B's dearer ones.
    # Every other position is spread one-per-club so the cap bites nowhere else.
    spec = [(sr.DEF, "A", 40) for _ in range(5)]
    spec += [(sr.DEF, "B", 90) for _ in range(5)]
    spec += [(sr.GKP, f"G{i}", 40) for i in range(2)]
    spec += [(sr.MID, f"M{i}", 40) for i in range(5)]
    spec += [(sr.FWD, f"F{i}", 40) for i in range(3)]
    players = make_players(spec)
    cost = sr.min_cost_to_fill(players, set())
    # 3 cheap A defenders + 2 dearer B ones, not 5 x 40.
    assert cost == (3 * 40 + 2 * 90) + (2 * 40) + (5 * 40) + (3 * 40)


def test_infeasible_when_one_club_cannot_supply_a_whole_position():
    """Five midfielders all at one club is not a squad anyone can own.

    Found by a fixture that was wrong rather than by design — the rules returned
    infeasible, correctly, for a pool that looked perfectly affordable.
    """
    spec = [(sr.MID, "E", 40) for _ in range(5)]      # only club E has midfielders
    spec += [(sr.DEF, f"D{i}", 40) for i in range(5)]
    spec += [(sr.GKP, f"G{i}", 40) for i in range(2)]
    spec += [(sr.FWD, f"F{i}", 40) for i in range(3)]
    players = make_players(spec)
    assert sr.min_cost_to_fill(players, set()) == sr.INFEASIBLE


# --- position quotas --------------------------------------------------------

def test_position_quota_blocks_further_picks():
    players = league()
    gks = ids_where(players, position=sr.GKP)[:2]
    third = next(p for p in players.values() if p.position == sr.GKP and p.id not in gks)
    assert sr.blocked_reason(players, set(gks), third) == "GKP full"


# --- affordability ----------------------------------------------------------

def test_min_cost_to_fill_an_empty_squad():
    players = league()
    # 15 players at the cheapest available, respecting 3-per-club.
    assert sr.min_cost_to_fill(players, set()) > 0
    assert sr.min_cost_to_fill(players, set()) < sr.BUDGET


def test_expensive_pick_refused_when_it_would_strand_the_squad():
    """The core rule: money left is not money spendable.

    Remaining budget has to cover every slot still empty, so a player can be
    well within the nominal remainder and still be unaffordable.
    """
    # 14 cheap slots would cost 14 x 40 = 560. With one 500 pick, 500+560 > 1000.
    players = league(cheap=40, dear=500)
    dear = next(p for p in players.values() if p.cost == 500)
    assert sr.blocked_reason(players, set(), dear) == "too expensive"
    # ...but the same player is fine when almost everything is already bought.
    cheap_ids = [p.id for p in players.values() if p.cost == 40]
    assert sr.blocked_reason(players, set(), players[cheap_ids[0]]) is None


def test_max_next_excludes_players_already_owned():
    """The regression this module was created for.

    `blocked_reason` returns None for an owned player so it stays clickable to
    remove. A max-affordable scan that does not skip owned players reports the
    price of a player you already have, and the budget shown is a fiction.
    """
    spec = [(sr.FWD, "A", 150)]                       # the expensive one, owned
    spec += [(sr.GKP, f"G{i}", 40) for i in range(2)]
    spec += [(sr.DEF, f"D{i}", 40) for i in range(5)]
    spec += [(sr.MID, f"M{i}", 40) for i in range(5)]
    spec += [(sr.FWD, f"F{i}", 40) for i in range(2)]
    spec += [(sr.FWD, "Z", 45)]                       # the dearest still buyable
    players = make_players(spec)
    picked = {1}                                      # own the 150 forward
    mx = sr.max_affordable_next(players, picked)
    assert mx != 150, "must not report the price of a player already owned"
    assert mx == 45


def test_max_next_is_none_once_the_squad_is_full():
    players = league()
    picked = set()
    for pos, need in sr.QUOTA.items():
        for p in players.values():
            if len([x for x in picked if players[x].position == pos]) >= need:
                break
            if p.position == pos and p.id not in picked \
                    and not sr.blocked_reason(players, picked, p):
                picked.add(p.id)
    assert len(picked) == 15
    assert sr.max_affordable_next(players, picked) is None


def test_max_next_shrinks_as_money_is_spent():
    players = league(cheap=40, dear=120)
    picked, seen = set(), []
    for _ in range(6):
        mx = sr.max_affordable_next(players, picked)
        seen.append(mx)
        nxt = next((p for p in players.values()
                    if p.id not in picked and not sr.blocked_reason(players, picked, p)
                    and p.cost == 120), None)
        if not nxt:
            break
        picked.add(nxt.id)
    assert seen == sorted(seen, reverse=True), f"budget should not grow: {seen}"


def test_infeasible_when_the_pool_cannot_complete_a_squad():
    players = make_players([(sr.GKP, "A", 40)])       # nowhere near 15 players
    assert sr.min_cost_to_fill(players, set()) == sr.INFEASIBLE


# --- whole-squad problems ---------------------------------------------------

def test_problems_reports_each_violation():
    spec = [(sr.DEF, "A", 900)] * 4                   # 4 from one club, way over budget
    players = make_players(spec)
    probs = sr.problems(players, {1, 2, 3, 4})
    assert any("max is 3" in p for p in probs)
    assert any("over budget" in p for p in probs)


def test_a_legal_squad_has_no_problems():
    players = league()
    picked = set()
    for pos, need in sr.QUOTA.items():
        for p in players.values():
            if len([x for x in picked if players[x].position == pos]) >= need:
                break
            if p.position == pos and not sr.blocked_reason(players, picked, p):
                picked.add(p.id)
    assert sr.problems(players, picked) == []


def test_a_bigger_budget_raises_the_ceiling():
    """From GW2 the ceiling is per-manager, so it is passed in rather than assumed.

    Prices move and selling returns only half of any gain, so two managers with
    the same fifteen players can have different budgets.
    """
    players = league(cheap=40, dear=500)
    dear = next(p for p in players.values() if p.cost == 500)
    assert sr.blocked_reason(players, set(), dear) == "too expensive"
    assert sr.blocked_reason(players, set(), dear, budget=sr.BUDGET + 200) is None


def test_check_reports_the_budget_it_used():
    players = league()
    res = sr.check(players, set(), budget=1043, budget_source="fpl")
    assert res["budget"] == 1043
    assert res["budget_source"] == "fpl"
    assert res["remaining"] == 1043


# --- the API payload --------------------------------------------------------

def test_check_returns_everything_the_builder_needs():
    players = league()
    res = sr.check(players, set())
    for key in ("size", "spend", "remaining", "counts", "clubs",
                "min_cost_to_fill", "max_next", "blocked", "problems", "complete"):
        assert key in res
    assert res["size"] == 0 and res["remaining"] == sr.BUDGET
    assert res["complete"] is False


def test_check_marks_complete_only_for_a_legal_full_squad():
    players = league()
    picked = set()
    for pos, need in sr.QUOTA.items():
        for p in players.values():
            if len([x for x in picked if players[x].position == pos]) >= need:
                break
            if p.position == pos and not sr.blocked_reason(players, picked, p):
                picked.add(p.id)
    res = sr.check(players, picked)
    assert res["size"] == 15 and res["complete"] is True and res["problems"] == []


def test_check_never_blocks_a_player_already_picked():
    players = league()
    picked = {p.id for p in list(players.values())[:3]}
    res = sr.check(players, picked)
    assert not (set(res["blocked"]) & picked)


# --- swapping ---------------------------------------------------------------

def _full_squad(players):
    picked = set()
    for pos, need in sr.QUOTA.items():
        for p in players.values():
            if len([x for x in picked if players[x].position == pos]) >= need:
                break
            if p.position == pos and not sr.blocked_reason(players, picked, p):
                picked.add(p.id)
    return picked


def test_swap_must_be_same_position():
    """A full squad has exact quotas, so a cross-position swap breaks them."""
    players = league()
    picked = _full_squad(players)
    out = next(p for p in picked if players[p].position == sr.MID)
    incoming = next(p for p in players.values()
                    if p.position == sr.FWD and p.id not in picked)
    why = sr.can_swap(players, picked, out, incoming.id)
    assert why and "cannot replace" in why


def test_swap_within_a_club_at_the_limit_is_allowed():
    """Three from a club stays three. Checking the cap without removing the
    outgoing player first would wrongly refuse this."""
    spec = [(sr.MID, "FULL", 40) for _ in range(3)]        # our three
    spec += [(sr.MID, "FULL", 40)]                          # a fourth to swap in
    spec += [(sr.DEF, f"D{i}", 40) for i in range(5)]
    spec += [(sr.GKP, f"G{i}", 40) for i in range(2)]
    spec += [(sr.MID, f"M{i}", 40) for i in range(2)]
    spec += [(sr.FWD, f"F{i}", 40) for i in range(3)]
    players = make_players(spec)
    picked = {1, 2, 3} | {p.id for p in players.values() if p.id > 4}
    assert len(picked) == 15
    assert sr.can_swap(players, picked, 1, 4) is None       # FULL -> FULL, fine


def test_swap_that_would_be_a_fourth_from_a_club_is_refused():
    spec = [(sr.MID, "FULL", 40) for _ in range(3)]
    spec += [(sr.MID, "FULL", 40)]                          # would be the 4th
    spec += [(sr.DEF, f"D{i}", 40) for i in range(5)]
    spec += [(sr.GKP, f"G{i}", 40) for i in range(2)]
    spec += [(sr.MID, "OTHER", 40), (sr.MID, "OTHER2", 40)]
    spec += [(sr.FWD, f"F{i}", 40) for i in range(3)]
    players = make_players(spec)
    picked = {1, 2, 3} | {p.id for p in players.values() if p.id > 4}
    out = next(p for p in picked if players[p].team == "OTHER")
    why = sr.can_swap(players, picked, out, 4)
    assert why and "4 from FULL" in why


def test_swap_reports_how_much_short_you_are():
    """A refusal should say what is wrong, not just refuse."""
    spec = [(sr.MID, "A", 40)] + [(sr.MID, "B", 200)]
    spec += [(sr.DEF, f"D{i}", 40) for i in range(5)]
    spec += [(sr.GKP, f"G{i}", 40) for i in range(2)]
    spec += [(sr.MID, f"M{i}", 40) for i in range(4)]
    spec += [(sr.FWD, f"F{i}", 40) for i in range(3)]
    players = make_players(spec)
    picked = {p.id for p in players.values() if p.id != 2}
    why = sr.can_swap(players, picked, 1, 2, budget=600)
    assert why and "short" in why


def test_swap_options_splits_allowed_from_blocked():
    players = league()
    picked = _full_squad(players)
    incoming = next(p for p in players.values()
                    if p.position == sr.MID and p.id not in picked)
    res = sr.swap_options(players, picked, incoming.id)
    assert res["incoming"] == incoming.id
    assert set(res["allowed"]) | set(res["blocked"]) == picked
    # Only midfielders can be swapped for a midfielder.
    for pid in res["allowed"]:
        assert players[pid].position == sr.MID


def test_cannot_swap_a_player_you_do_not_own():
    players = league()
    picked = _full_squad(players)
    outsider = next(p for p in players.values() if p.id not in picked)
    incoming = next(p for p in players.values()
                    if p.id not in picked and p.id != outsider.id)
    assert sr.can_swap(players, picked, outsider.id, incoming.id) == \
        "that player is not in your squad"


# --- owning players through a price rise ------------------------------------

def test_owned_players_count_at_their_selling_value():
    """A player you hold costs you the sale you forgo, not their listed price."""
    players = {1: sr.Player(id=1, position=sr.MID, team="A", cost=70, effective=65)}
    assert players[1].budget_cost() == 65
    players[2] = sr.Player(id=2, position=sr.MID, team="B", cost=70)
    assert players[2].budget_cost() == 70      # not owned: full price


def test_a_price_rise_does_not_make_an_owned_squad_illegal():
    """The bug a user hit: hold fifteen through a rise and the listed total can
    exceed what you could re-buy them for. That is normal, not over budget."""
    spec = [(sr.GKP, f"G{i}", 40) for i in range(2)]
    spec += [(sr.DEF, f"D{i}", 40) for i in range(5)]
    spec += [(sr.MID, f"M{i}", 40) for i in range(5)]
    spec += [(sr.FWD, f"F{i}", 40) for i in range(3)]
    owned = sr.make_players(spec) if hasattr(sr, "make_players") else None
    players = {i + 1: sr.Player(id=i + 1, position=pos, team=team, cost=cost)
               for i, (pos, team, cost) in enumerate(spec)}
    picked = set(players)
    budget = sum(p.cost for p in players.values())      # exactly affordable

    # Now every price rises by 0.5, but selling still returns the old value.
    for p in players.values():
        p.effective = p.cost        # sell value pinned at what was paid
        p.cost += 5
    assert sum(p.cost for p in players.values()) > budget, "listed total now exceeds budget"
    assert sr.problems(players, picked, budget=budget) == [], \
        "a squad you already own must not become over budget on a price rise"


def test_a_new_signing_still_costs_the_listed_price():
    players = {1: sr.Player(id=1, position=sr.MID, team="A", cost=70, effective=65)}
    players[2] = sr.Player(id=2, position=sr.MID, team="B", cost=90)
    # Swapping the owned 70-listed/65-selling player for a 90 costs 25, not 20.
    st = sr.state_of(players, {1})
    assert st.spend == 65
    after = st.spend - players[1].budget_cost() + players[2].budget_cost()
    assert after == 90
