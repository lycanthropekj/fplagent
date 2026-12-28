"""Tests for selling prices and per-manager budgets.

£100.0m is only true in Gameweek 1. After that, prices move and selling returns
the purchase price plus *half* of any gain — so every manager's budget differs,
and a squad's worth is not the sum of its listed prices.

Getting this wrong does not raise. It quietly overstates what a manager can
spend and produces transfer advice they cannot afford to follow.
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import pricing


# --- the selling rule -------------------------------------------------------

def test_profit_is_halved_and_rounded_down():
    """Buy at £5.0m, rise to £5.3m: the £0.3m gain halves to £0.15m and rounds
    DOWN to £0.1m, so it sells for £5.1m — not £5.3m."""
    assert pricing.sell_value(50, 53) == 51
    assert pricing.sell_value(50, 54) == 52     # exactly £0.2m of profit
    assert pricing.sell_value(50, 52) == 51     # first £0.1m of profit
    assert pricing.sell_value(50, 51) == 50     # £0.05m rounds away entirely


def test_losses_are_taken_in_full():
    """Only gains are shared. A fall is entirely the manager's problem."""
    assert pricing.sell_value(50, 47) == 47
    assert pricing.sell_value(155, 150) == 150


def test_unchanged_price_sells_for_what_it_cost():
    assert pricing.sell_value(50, 50) == 50


def test_selling_never_exceeds_the_listed_price():
    for purchase in range(38, 160, 3):
        for now in range(38, 160, 3):
            sv = pricing.sell_value(purchase, now)
            assert sv <= max(purchase, now)
            assert sv <= now or now < purchase


# --- squad value ------------------------------------------------------------

def test_squad_value_is_not_the_sum_of_listed_prices():
    """The distinction the whole module exists for."""
    picks = [(50, 56), (60, 64), (100, 100)]      # two risers, one flat
    listed = sum(now for _, now in picks)
    assert pricing.squad_sell_value(picks) == 53 + 62 + 100
    assert pricing.squad_sell_value(picks) < listed


def test_missing_purchase_price_falls_back_to_current():
    """Conservative on purpose: assuming no profit understates the budget, and
    understating it merely forgoes a transfer. Overstating it proposes one that
    cannot be funded."""
    assert pricing.squad_sell_value([(None, 55)]) == 55
    assert pricing.squad_sell_value([(0, 55)]) == 55


def test_budget_for_rebuild_adds_the_bank():
    picks = [(50, 56), (60, 64)]
    assert pricing.budget_for_rebuild(picks, bank=25) == 53 + 62 + 25


# --- whose number wins ------------------------------------------------------

def test_gameweek_one_is_the_only_level_start():
    budget, source = pricing.effective_budget([], bank=0, gw=1)
    assert budget == 1000
    assert "gw1" in source


def test_fpl_figures_win_when_available():
    """Someone who linked mid-season has purchase prices we never saw, so FPL's
    own team value is the only trustworthy figure."""
    picks = [(50, 56)]                     # our estimate says 53
    budget, source = pricing.effective_budget(picks, bank=5, fpl_team_value=1012,
                                              fpl_bank=8, gw=10)
    assert budget == 1020                  # 1012 + 8, ours ignored
    assert source == "fpl"


def test_falls_back_to_tracked_prices_without_fpl():
    picks = [(50, 56), (60, 64)]
    budget, source = pricing.effective_budget(picks, bank=10, gw=10)
    assert budget == 53 + 62 + 10
    assert "tracked" in source


def test_reconcile_surfaces_the_gap_instead_of_hiding_it():
    picks = [(50, 56)]                     # ours: 53
    r = pricing.reconcile(picks, bank=0, fpl_team_value=60, fpl_bank=0)
    assert r["computed_value"] == 53
    assert r["fpl_value"] == 60
    assert r["delta"] == 7                 # we under-counted by £0.7m
    assert r["authoritative"] == "fpl"


def test_reconcile_stays_local_when_fpl_has_nothing():
    r = pricing.reconcile([(50, 56)], bank=0, fpl_team_value=None, fpl_bank=None)
    assert r["authoritative"] == "local"
    assert r["delta"] is None


# --- the divergence the user asked about ------------------------------------

def test_two_managers_with_the_same_squad_can_have_different_budgets():
    """The point of all this: an early buyer ends up richer than a late one.

    Both now own the same fifteen players at the same listed prices. The
    comparison has to include the bank, because they spent different amounts to
    get there — an early buyer who paid £5.0m still has the £1.0m the late buyer
    handed over, on top of banking half the rise.
    """
    start, now = 1000, 60
    early_picks = [(50, now)] * 15         # bought at £5.0m, before the rise
    late_picks = [(now, now)] * 15         # bought today at £6.0m
    early_bank = start - 15 * 50           # what they did not have to spend
    late_bank = start - 15 * now

    early, _ = pricing.effective_budget(early_picks, bank=early_bank, gw=10)
    late, _ = pricing.effective_budget(late_picks, bank=late_bank, gw=10)

    assert early == 15 * 55 + 250          # sells at 50 + half of the 10 rise
    assert late == 15 * 60 + 100
    assert early > late, "buying before a rise must leave you better off"
    assert early - late == 75               # £7.5m of accumulated team value


def test_selling_value_alone_is_not_wealth():
    """A late buyer's squad *sells* for more while they are poorer overall.

    Worth pinning down: reading squad value without the bank inverts the
    comparison and makes the wrong manager look richer.
    """
    now = 60
    early = pricing.squad_sell_value([(50, now)] * 15)
    late = pricing.squad_sell_value([(now, now)] * 15)
    assert late > early                     # counterintuitive but correct
    assert early == 825 and late == 900


# --- money conservation -----------------------------------------------------

def test_budget_survives_saving_a_squad_that_costs_less():
    """The bug a user caught: budget read £98.5m the day after a £100.0m start.

    A suggestion deliberately holds money back. If the save path stores the
    form's bank field instead of the leftover, that money is destroyed and the
    manager is quietly poorer every time they save.
    """
    STARTING = 1000
    cost = 985                              # a suggestion that kept £1.5m back
    bank = STARTING - cost
    picks = [(None, cost)]                  # squad valued at what it cost
    budget, _ = pricing.effective_budget(picks, bank=bank, gw=1)
    assert budget == STARTING, "squad value plus bank must still equal the budget"


def test_money_is_conserved_across_repeated_saves():
    """Saving the same squad repeatedly must not shrink the budget each time."""
    STARTING, cost = 1000, 985
    budget = STARTING
    for _ in range(5):
        bank = budget - cost
        budget, _ = pricing.effective_budget([(None, cost)], bank=bank, gw=1)
        assert budget == STARTING


def test_a_cheaper_squad_leaves_more_in_the_bank():
    for cost in (1000, 985, 950, 900):
        bank = 1000 - cost
        budget, _ = pricing.effective_budget([(None, cost)], bank=bank, gw=1)
        assert budget == 1000
        assert bank == 1000 - cost
