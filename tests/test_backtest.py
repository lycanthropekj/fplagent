"""Tests for the backtest harness.

The load-bearing one is `test_no_look_ahead`. Every other number this harness
produces is meaningless if future data leaks into a past projection, and a leak
does not raise — it just makes the model look brilliant. So it is tested
directly: corrupt the future, and confirm nothing about the past moves.
"""
from __future__ import annotations

import math
import os
import sqlite3
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import backtest as bt, db


# --- statistics -------------------------------------------------------------

def test_spearman_on_known_relationships():
    assert bt.spearman([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)
    assert bt.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    # Monotone but non-linear: Spearman sees 1.0 where Pearson would not.
    assert bt.spearman([1, 2, 3, 4], [1, 4, 9, 16]) == pytest.approx(1.0)
    assert bt.pearson([1, 2, 3, 4], [1, 4, 9, 16]) < 1.0


def test_ties_get_average_ranks():
    assert bt._ranks([5, 5, 9]) == [1.5, 1.5, 3.0]
    assert bt._ranks([7, 7, 7]) == [2.0, 2.0, 2.0]


def test_correlation_of_a_constant_is_undefined_not_zero():
    """A flat prediction has no variance; reporting 0.0 would imply it was
    measured and found useless, rather than not measurable at all."""
    assert math.isnan(bt.spearman([1, 1, 1], [1, 2, 3]))
    assert math.isnan(bt.pearson([2, 2, 2], [1, 2, 3]))


def test_error_metrics():
    assert bt.rmse([1.0, 2.0], [1.0, 2.0]) == 0.0
    assert bt.rmse([0.0, 0.0], [3.0, 4.0]) == pytest.approx(3.5355, abs=1e-3)
    assert bt.mae([0.0, 0.0], [3.0, 4.0]) == pytest.approx(3.5)


def test_top_n_precision():
    pred = [10, 9, 8, 1, 2, 3]
    assert bt.top_n_precision(pred, [10, 9, 8, 1, 2, 3], n=3) == 1.0
    assert bt.top_n_precision(pred, [1, 2, 3, 10, 9, 8], n=3) == 0.0
    assert math.isnan(bt.top_n_precision([1, 2], [1, 2], n=5))


def test_calibration_reports_bias():
    # Predictions consistently 2 points under the truth.
    pred = [float(i % 5) for i in range(200)]
    act = [p + 2.0 for p in pred]
    bins = bt.calibration(pred, act, bins=3)
    assert bins
    for b in bins:
        assert b["mean_actual"] - b["mean_predicted"] == pytest.approx(2.0, abs=1e-6)


# --- the harness ------------------------------------------------------------

@pytest.fixture
def hist_conn():
    """A tiny two-team season with ten gameweeks."""
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript(db.SCHEMA)
    players = []
    for el in range(1, 21):
        pos = [1, 2, 3, 4][el % 4]
        players.append(("S", el, 1000 + el, f"P{el}", pos, "Alpha" if el <= 10 else "Beta"))
    c.executemany(
        """INSERT INTO hist_player (season,element,code,web_name,position,team_name)
           VALUES (?,?,?,?,?,?)""", players)

    rows = []
    for gw in range(1, 11):
        for el in range(1, 21):
            home = (el <= 10) == (gw % 2 == 0)
            team = "Alpha" if el <= 10 else "Beta"
            rows.append(("S", el, gw, gw, (el % 7), 0.0, 40 + el, 90, 1,
                         0, 0, 0, 1, 0, 0, 10, 0, 0,
                         0.1, 0.1, 1.0, 6.0, int(home), 2 if el <= 10 else 1, team))
    c.executemany(
        """INSERT INTO hist_gw
           (season,element,gw,fixture,total_points,xp,value,minutes,starts,
            goals_scored,assists,clean_sheets,goals_conceded,saves,bonus,bps,
            yellow_cards,red_cards,expected_goals,expected_assists,
            expected_goals_conceded,defensive_contribution,was_home,opponent_team,team_name)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", rows)
    c.commit()
    return c


def _rate_fingerprint(st) -> dict:
    return {el: (round(r.xg90, 9), round(r.xa90, 9), round(r.defcon90, 9),
                 round(r.start_rate, 9), round(r.weighted_90s, 9))
            for el, r in st.rates.items()}


def test_no_look_ahead(hist_conn):
    """Corrupting the future must not change a past projection.

    Every gameweek from 6 onward is rewritten with absurd values. If any of it
    reaches a gameweek-6 projection, the fingerprints diverge and the harness is
    silently reporting hindsight as skill.
    """
    before = _rate_fingerprint(bt.state_at(hist_conn, "S", 6))
    before_att = dict(bt.state_at(hist_conn, "S", 6).ctx.att)

    hist_conn.execute(
        """UPDATE hist_gw SET total_points=999, expected_goals=99.0, expected_assists=99.0,
               defensive_contribution=99.0, minutes=90, goals_conceded=99
             WHERE season='S' AND gw >= 6""")
    hist_conn.commit()

    after = _rate_fingerprint(bt.state_at(hist_conn, "S", 6))
    after_att = dict(bt.state_at(hist_conn, "S", 6).ctx.att)
    assert after == before, "future gameweeks leaked into the rate estimates"
    assert after_att == before_att, "future results leaked into team strength"


def test_state_uses_more_evidence_as_the_season_progresses(hist_conn):
    early = bt.state_at(hist_conn, "S", 3)
    late = bt.state_at(hist_conn, "S", 10)
    assert late.rates[1].weighted_90s > early.rates[1].weighted_90s


def test_burn_in_state_is_empty_at_gameweek_one(hist_conn):
    """Before a ball is kicked there is nothing to estimate from, and the
    harness must say so rather than invent rates."""
    st = bt.state_at(hist_conn, "S", 1)
    assert st.rates == {}


def test_projection_covers_players_with_fixtures(hist_conn):
    st = bt.state_at(hist_conn, "S", 6)
    proj = bt.project_gw_historical(hist_conn, st, 6)
    assert len(proj) == 20
    for v in proj.values():
        assert v["xpts"] >= 0.0
        assert "actual" in v and "form" in v and "ppg" in v


def test_persistence_ceiling_is_computed_over_starters(hist_conn):
    ceil = bt.persistence_ceiling(hist_conn, "S")
    assert ceil["n"] > 0
    assert ceil["min_minutes"] == 60


def test_horizon_evaluation_aggregates_multiple_gameweeks(hist_conn):
    res = bt.evaluate_horizon(hist_conn, "S", horizon=3, starts=(5,), min_p_start=0.0)
    assert res["horizon"] == 3
    assert res["n"] > 0
    # Three gameweeks of a player scoring el%7 each week must exceed one week.
    assert res["mean_actual_total"] > 0
