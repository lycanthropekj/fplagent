"""Tests for the bits that would fail silently.

Every test here corresponds to something that was actually wrong at some point
during the build, or to an invariant whose violation produces a plausible-looking
but incorrect recommendation. Ranking bugs do not raise exceptions — they just
quietly give you bad advice for 38 weeks — so these assert on numbers, not on
"did it run".
"""
from __future__ import annotations

import os
import sqlite3
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import db, ingest, optimizer as opt, projections as pj


# --- scoring model ----------------------------------------------------------

def test_poisson_tail_matches_known_values():
    # P(X>=1) = 1 - e^-1
    assert pj.poisson_sf(1, 1.0) == pytest.approx(0.6321, abs=1e-3)
    # A defender averaging ~9 actions clears the 10 threshold well under half
    # the time. If this ever returns ~1.0 the model is treating the season
    # average as a per-match certainty, which massively overrates defenders.
    assert 0.25 < pj.poisson_sf(10, 9.07) < 0.50
    assert pj.poisson_sf(0, 5.0) == 1.0
    assert pj.poisson_sf(5, 0.0) == 0.0


def test_defcon_thresholds_differ_by_position():
    # Defenders need 10 actions, midfielders 12 — using one number for both
    # would systematically misprice every midfielder in the game.
    assert pj.DEFCON_THRESHOLD[pj.DEF] == 10
    assert pj.DEFCON_THRESHOLD[pj.MID] == 12
    assert pj.GKP not in pj.DEFCON_THRESHOLD  # keepers are not eligible
    same_rate = 11.0
    p_def = pj.poisson_sf(pj.DEFCON_THRESHOLD[pj.DEF], same_rate)
    p_mid = pj.poisson_sf(pj.DEFCON_THRESHOLD[pj.MID], same_rate)
    assert p_def > p_mid


# --- team strength ----------------------------------------------------------

def _fake_teams(strength: int | None):
    return {i: {"id": i, "short_name": f"T{i}",
                "strength_attack_home": strength, "strength_attack_away": strength,
                "strength_defence_home": strength, "strength_defence_away": strength}
            for i in range(1, 5)}


def test_fpl_ratings_ignored_when_unpublished():
    """Pre-season FPL serves 0 for every strength field.

    Consuming those zeros collapses every multiplier and hands every team an
    identical clean-sheet probability — which is exactly the bug that made a
    Bournemouth defender look as safe as a Liverpool one.
    """
    assert pj._strength_from_ratings(_fake_teams(0)) is None
    assert pj._strength_from_ratings(_fake_teams(None)) is None
    assert pj._strength_from_ratings(_fake_teams(1200)) is not None


def test_fdr_fallback_separates_strong_and_weak_teams():
    teams = _fake_teams(0)
    # Team 1 is strong: opponents are always given difficulty 5 against them.
    # Team 4 is weak: opponents are given difficulty 2.
    fixtures = []
    for opp in (2, 3, 4):
        fixtures.append({"team_h": 1, "team_a": opp, "team_h_difficulty": 2,
                         "team_a_difficulty": 5})
        fixtures.append({"team_h": 4, "team_a": opp, "team_h_difficulty": 4,
                         "team_a_difficulty": 2})
    att, dfn = pj._strength_from_fdr(teams, fixtures)
    assert att[(1, True)] > att[(4, True)]
    # A strong team suppresses the opponent, so its defence multiplier is < 1.
    assert dfn[(1, True)] < 1.0 < dfn[(4, True)]


def test_clean_sheet_probability_varies_by_opponent():
    """The symptom that exposed the strength bug: identical P(CS) for everyone."""
    ctx = pj.Context()
    ctx.teams = _fake_teams(0)
    ctx.att = {(1, True): 1.6, (1, False): 1.6, (4, True): 0.6, (4, False): 0.6}
    ctx.dfn = {(1, True): 0.6, (1, False): 0.6, (4, True): 1.6, (4, False): 1.6}
    strong_concedes = pj.expected_goals(ctx, 4, 1, False)   # weak side at strong side
    weak_concedes = pj.expected_goals(ctx, 1, 4, True)      # strong side at weak side
    assert weak_concedes > strong_concedes
    assert strong_concedes > 0.15  # not pinned to the floor


# --- name matching ----------------------------------------------------------

@pytest.fixture
def conn():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript(db.SCHEMA)
    c.executemany("INSERT INTO team (id,name,short_name) VALUES (?,?,?)",
                  [(1, "Chelsea", "CHE"), (2, "Ipswich", "IPS"), (3, "Man Utd", "MUN")])
    rows = [
        (1, 101, "Palmer", "Cole", "Palmer", 1, 3, 105),
        (2, 102, "Palmer", "Kayden", "Palmer", 2, 2, 45),
        (3, 103, "B.Fernandes", "Bruno", "Fernandes", 3, 3, 120),
        (4, 104, "Gyökeres", "Viktor", "Gyökeres", 1, 4, 90),
    ]
    c.executemany(
        """INSERT INTO player (id,code,web_name,first_name,second_name,team_id,position,
                               now_cost,updated_at) VALUES (?,?,?,?,?,?,?,?,'x')""", rows)
    c.commit()
    return c


def test_accents_and_initials_resolve(conn):
    assert ingest.match_player(conn, "Gyokeres")["player_id"] == 4
    assert ingest.match_player(conn, "B.Fernandes")["player_id"] == 3


def test_duplicate_names_are_flagged_not_guessed(conn):
    """Two Palmers. Guessing silently corrupts every later recommendation."""
    m = ingest.match_player(conn, "Palmer")
    assert m["confidence"] < 0.9, "ambiguous name must not auto-accept"


def test_team_hint_resolves_duplicates(conn):
    """A club badge is visible in the screenshot and must break the tie.

    A bonus on the matching club cannot do this — tied candidates already sit
    at the 1.0 ceiling — so the non-matching clubs are penalised instead.
    """
    che = ingest.match_player(conn, "Palmer", team_hint="CHE")
    ips = ingest.match_player(conn, "Palmer", team_hint="IPS")
    assert che["player_id"] == 1 and che["confidence"] >= 0.9
    assert ips["player_id"] == 2 and ips["confidence"] >= 0.9


def test_unknown_name_returns_no_match(conn):
    assert ingest.match_player(conn, "Zzzz Nobody")["player_id"] is None


# --- squad legality ---------------------------------------------------------

def _legal_squad(conn):
    """15 players: 2 GKP, 5 DEF, 5 MID, 3 FWD, 3 teams, cheap enough to fit."""
    conn.execute("DELETE FROM player")
    conn.executemany("INSERT OR IGNORE INTO team (id,name,short_name) VALUES (?,?,?)",
                     [(i, f"Team{i}", f"T{i}") for i in range(1, 8)])
    rows, pid = [], 1
    for pos, n in ((1, 2), (2, 5), (3, 5), (4, 3)):
        for i in range(n):
            rows.append((pid, 1000 + pid, f"P{pid}", "F", f"L{pid}", (pid % 7) + 1, pos, 50))
            pid += 1
    conn.executemany(
        """INSERT INTO player (id,code,web_name,first_name,second_name,team_id,position,
                               now_cost,updated_at) VALUES (?,?,?,?,?,?,?,?,'x')""", rows)
    conn.commit()
    return [r[0] for r in rows]


def test_valid_squad_passes(conn):
    assert ingest.validate_squad(conn, _legal_squad(conn)) == []


def test_squad_rules_are_enforced(conn):
    ids = _legal_squad(conn)
    assert any("needs 15" in e for e in ingest.validate_squad(conn, ids[:14]))
    assert any("duplicate" in e for e in ingest.validate_squad(conn, ids[:14] + [ids[0]]))
    # Force 4 players from one club.
    conn.execute("UPDATE player SET team_id=1 WHERE id IN (1,2,3,4)")
    conn.commit()
    assert any("max is 3" in e for e in ingest.validate_squad(conn, ids))


def test_over_budget_is_rejected(conn):
    ids = _legal_squad(conn)
    conn.execute("UPDATE player SET now_cost=100")  # 15 x £10.0m = £150m
    conn.commit()
    assert any("over budget" in e for e in ingest.validate_squad(conn, ids))


# --- optimiser --------------------------------------------------------------

def _toy_universe(n_per_pos: int = 14):
    """A synthetic league where better players cost more, so the optimiser has
    a real trade-off to solve rather than a free lunch."""
    players, xpts, pid = {}, {1: {}}, 1
    for pos, count in ((1, n_per_pos), (2, n_per_pos), (3, n_per_pos), (4, n_per_pos)):
        for i in range(count):
            players[pid] = {"position": pos, "team_id": (pid % 12) + 1,
                            "now_cost": 40 + i * 5}
            xpts[1][pid] = {"xpts": 1.0 + i * 0.4, "p_start": 0.9, "n_fixtures": 1}
            pid += 1
    return players, xpts


def test_squad_respects_every_constraint():
    players, xpts = _toy_universe()
    res = opt.build_squad(players, xpts, [1], budget=opt.BUDGET, time_limit=30)
    squad = res["squad"]
    assert len(squad) == 15
    assert res["cost"] <= opt.BUDGET
    counts: dict[int, int] = {}
    teams: dict[int, int] = {}
    for p in squad:
        counts[players[p]["position"]] = counts.get(players[p]["position"], 0) + 1
        teams[players[p]["team_id"]] = teams.get(players[p]["team_id"], 0) + 1
    assert counts == opt.SQUAD_QUOTA
    assert max(teams.values()) <= opt.MAX_PER_TEAM


def test_tighter_budget_yields_a_cheaper_squad():
    players, xpts = _toy_universe()
    rich = opt.build_squad(players, xpts, [1], budget=1000, time_limit=30)
    poor = opt.build_squad(players, xpts, [1], budget=850, time_limit=30)
    assert poor["cost"] <= 850 < rich["cost"] + 1
    assert poor["objective"] <= rich["objective"]


def test_xi_is_a_legal_formation_with_a_keeper():
    players, xpts = _toy_universe()
    squad = opt.build_squad(players, xpts, [1], time_limit=30)["squad"]
    xi = opt.pick_xi(players, squad, xpts[1])
    assert len(xi["xi"]) == 11 and len(xi["bench"]) == 4
    pos = [players[p]["position"] for p in xi["xi"]]
    assert pos.count(1) == 1 and pos.count(2) >= 3 and pos.count(3) >= 2 and pos.count(4) >= 1
    # The captain must be in the XI, and worth the armband.
    assert xi["captain"] in xi["xi"]
    assert xpts[1][xi["captain"]]["xpts"] == max(xpts[1][p]["xpts"] for p in xi["xi"])
    # Reserve keeper sits last — you cannot bench-boost your way around that.
    assert players[xi["bench"][-1]]["position"] == 1


def test_no_pointless_transfer_when_squad_is_already_optimal():
    """The discipline test: an optimiser that always finds a move burns
    transfers for nothing. Given its own best squad, it should sit still."""
    players, xpts = _toy_universe()
    squad = opt.build_squad(players, xpts, [1], time_limit=30)["squad"]
    plan = opt.plan_transfers(players, xpts, [1], current=squad, bank=0,
                              free_transfers=1, max_transfers=1, time_limit=30)
    assert plan["in"] == [] and plan["out"] == []


def test_hits_are_taken_only_when_they_pay():
    """A -4 must be earned. Two upgrades worth +0.5 each are not worth 4 points."""
    players, xpts = _toy_universe()
    squad = opt.build_squad(players, xpts, [1], time_limit=30)["squad"]
    plan = opt.plan_transfers(players, xpts, [1], current=squad, bank=0,
                              free_transfers=1, max_transfers=3, time_limit=30)
    assert plan["hits"] == 0


def test_horizon_weights_decay():
    w = opt.horizon_weights(5)
    assert w[0] == 1.0
    assert all(w[i] > w[i + 1] for i in range(len(w) - 1))


# --- squad variety ----------------------------------------------------------

def test_locked_players_are_kept_and_banned_ones_excluded():
    players, xpts = _toy_universe()
    keep = next(p for p, v in players.items() if v["position"] == opt.FWD)
    drop = next(p for p, v in players.items()
                if v["position"] == opt.MID and xpts[1][p]["xpts"] > 4)
    res = opt.build_squad(players, xpts, [1], locked={keep}, banned={drop}, time_limit=30)
    assert keep in res["squad"]
    assert drop not in res["squad"]


def test_different_from_forces_a_genuinely_different_squad():
    """Two colleagues clicking the same button should not get the same fifteen.

    Cheap to provide: excluding even the best player costs about 1% of projected
    points, so near-optimal squads are plentiful.
    """
    players, xpts = _toy_universe()
    first = opt.build_squad(players, xpts, [1], time_limit=30)
    second = opt.build_squad(players, xpts, [1], different_from=[first["squad"]],
                             min_difference=3, time_limit=30)
    shared = len(set(first["squad"]) & set(second["squad"]))
    assert shared <= opt.SQUAD_SIZE - 3
    # ...and the alternative is still a legal, near-as-good squad.
    assert len(second["squad"]) == 15
    assert second["objective"] <= first["objective"]


def test_each_alternative_differs_from_every_earlier_one():
    players, xpts = _toy_universe()
    offered = []
    for _ in range(3):
        res = opt.build_squad(players, xpts, [1], different_from=offered,
                              min_difference=3, time_limit=30)
        for prev in offered:
            assert len(set(res["squad"]) & set(prev)) <= opt.SQUAD_SIZE - 3
        offered.append(res["squad"])
    assert len(offered) == 3


def test_over_constraining_raises_rather_than_returning_junk():
    """Asking for the impossible must fail loudly, not hand back a broken squad."""
    players, xpts = _toy_universe(n_per_pos=6)
    keepers = [p for p, v in players.items() if v["position"] == opt.GKP]
    with pytest.raises(opt.Infeasible):
        opt.build_squad(players, xpts, [1], banned=set(keepers), time_limit=15)


# --- budget shaping and reserve ---------------------------------------------

def test_reserve_leaves_money_unspent():
    """Spending to the last penny leaves no room to move next week."""
    players, xpts = _toy_universe()
    full = opt.build_squad(players, xpts, [1], budget=1000, time_limit=30)
    held = opt.build_squad(players, xpts, [1], budget=980, time_limit=30)
    assert held["cost"] <= 980
    assert full["cost"] > held["cost"] or full["objective"] >= held["objective"]


def test_min_spend_stops_the_solver_hoarding():
    players, xpts = _toy_universe()
    res = opt.build_squad(players, xpts, [1], budget=1000, min_spend=960,
                          time_limit=30)
    assert 960 <= res["cost"] <= 1000


def test_position_budgets_shape_the_squad():
    """A spend band per position is what makes 'solid at the back' mean anything."""
    players, xpts = _toy_universe()
    bounds = {opt.GKP: (0, 120), opt.DEF: (330, 420),
              opt.MID: (0, 400), opt.FWD: (0, 350)}
    res = opt.build_squad(players, xpts, [1], budget=1000, pos_budget=bounds,
                          time_limit=30)
    spend = {}
    for p in res["squad"]:
        pos = players[p]["position"]
        spend[pos] = spend.get(pos, 0) + players[p]["now_cost"]
    assert 330 <= spend[opt.DEF] <= 420
    assert spend[opt.GKP] <= 120


def test_every_archetype_produces_a_legal_squad():
    """A shape that cannot be built is worse than no shape at all."""
    players, xpts = _toy_universe(n_per_pos=18)
    for name, shape in opt.ARCHETYPES.items():
        bounds = opt.archetype_bounds(shape, 1000)
        res = opt.build_squad(players, xpts, [1], budget=1000,
                              pos_budget=bounds, time_limit=30)
        counts: dict[int, int] = {}
        for p in res["squad"]:
            counts[players[p]["position"]] = counts.get(players[p]["position"], 0) + 1
        assert counts == opt.SQUAD_QUOTA, f"{name} produced an illegal squad"


def test_archetype_shares_are_sane():
    for name, shape in opt.ARCHETYPES.items():
        total = sum(shape.values())
        assert 0.97 <= total <= 1.03, f"{name} shares sum to {total}"
        # Only three forwards can start, so heavy spending there buys less than
        # it looks — an earlier wider set cost 7% of projected points.
        assert shape[opt.FWD] <= 0.34, f"{name} over-invests in forwards"


def test_archetype_bounds_bracket_the_target():
    bounds = opt.archetype_bounds({opt.DEF: 0.30}, 1000, tolerance=0.05)
    lo, hi = bounds[opt.DEF]
    assert lo == 250 and hi == 350


def test_evaluate_squad_matches_a_hand_computed_value():
    """The honest scorer used to report jittered variants at their true worth."""
    players = {i: {"position": p, "team_id": i, "now_cost": 50}
               for i, p in enumerate([1, 2, 2, 2, 3, 3, 4, 4, 4, 2, 2, 3, 3, 3, 1], 1)}
    xpts = {1: {i: {"xpts": 1.0, "p_start": 0.9, "n_fixtures": 1} for i in players}}
    squad = list(players)
    # Eleven starters at 1.0 plus the captain counted twice = 12.0.
    assert opt.evaluate_squad(players, xpts, [1], squad) == pytest.approx(12.0)


def test_jitter_is_stable_for_a_seed_and_differs_across_seeds():
    players, _ = _toy_universe()
    a = opt._jitter("user-7", players, 0.02)
    b = opt._jitter("user-7", players, 0.02)
    c = opt._jitter("user-8", players, 0.02)
    assert a == b, "same seed must give the same nudge"
    assert a != c, "different seeds must differ"
    assert all(0.98 <= v <= 1.02 for v in a.values())


# --- recommendations page ---------------------------------------------------

def test_fixture_run_counts_blanks_and_averages_goals():
    """A team with no fixture in a gameweek is blanking, and that has to show."""
    ctx = pj.Context()
    ctx.teams = _fake_teams(0)
    ctx.att = {(1, True): 1.2, (1, False): 1.0, (2, True): 1.0, (2, False): 0.9}
    ctx.dfn = {(1, True): 0.9, (1, False): 1.0, (2, True): 1.0, (2, False): 1.1}
    ctx.fixtures_by_gw = {
        1: [{"team_h": 1, "team_a": 2}],
        2: [],                                    # nobody plays: a blank
        3: [{"team_h": 2, "team_a": 1}],
    }
    from app import advisor
    run = advisor.fixture_run(ctx, 1, [1, 2, 3])
    assert run["games"] == 2
    assert run["blanks"] == 1
    assert run["xg_for"] > 0 and run["xg_against"] > 0


def test_fixture_run_handles_a_double_gameweek():
    ctx = pj.Context()
    ctx.teams = _fake_teams(0)
    ctx.att = {(1, True): 1.0, (1, False): 1.0, (2, True): 1.0, (2, False): 1.0}
    ctx.dfn = {(1, True): 1.0, (1, False): 1.0, (2, True): 1.0, (2, False): 1.0}
    ctx.fixtures_by_gw = {1: [{"team_h": 1, "team_a": 2}, {"team_h": 2, "team_a": 1}]}
    from app import advisor
    run = advisor.fixture_run(ctx, 1, [1])
    assert run["games"] == 2 and run["blanks"] == 0


def test_a_double_gameweek_is_never_counted_as_a_blank():
    """Weeks-minus-games gave minus one blank for a team playing twice."""
    ctx = pj.Context()
    ctx.teams = _fake_teams(0)
    ctx.att = {(1, True): 1.0, (1, False): 1.0, (2, True): 1.0, (2, False): 1.0}
    ctx.dfn = {(1, True): 1.0, (1, False): 1.0, (2, True): 1.0, (2, False): 1.0}
    ctx.fixtures_by_gw = {
        1: [{"team_h": 1, "team_a": 2}, {"team_h": 2, "team_a": 1}],   # double
        2: [],                                                          # blank
        3: [{"team_h": 1, "team_a": 2}],                                # normal
    }
    from app import advisor
    run = advisor.fixture_run(ctx, 1, [1, 2, 3])
    assert run["games"] == 3
    assert run["blanks"] == 1, "only gameweek 2 is a blank"
    assert run["doubles"] == 1
    assert run["blanks"] >= 0


# --- candidate pruning ------------------------------------------------------

def test_pool_keeps_the_cheapest_body_even_if_they_never_start():
    """The fifteenth slot wants the cheapest legal body, not the cheapest starter.

    The pool once shortlisted cheap players only if they cleared a start-probability
    bar, which excluded the very players a bench exists for. Measured against an
    unpruned solve that cost up to 0.58 projected points once the budget rose
    above £100.0m — invisible at GW1, where the two agree exactly.
    """
    players, xpts = {}, {1: {}}
    for i in range(1, 31):                       # thirty forwards, all expensive-ish
        players[i] = {"position": 4, "now_cost": 60 + i, "team_id": i % 5}
        xpts[1][i] = {"xpts": 5.0 + i * 0.1, "p_start": 0.9}
    # The cheapest forward in the game, who is not expected to start.
    players[99] = {"position": 4, "now_cost": 40, "team_id": 1}
    xpts[1][99] = {"xpts": 0.4, "p_start": 0.10}

    pool = opt._pool(players, xpts, [1], per_pos=5)

    assert 99 in pool, (
        "the cheapest player at the position must be reachable — a bench slot's "
        "job is to be cheap, not to play")


def test_pool_breaks_price_ties_on_quality():
    """Among players at the same price, the better one must not be dropped arbitrarily."""
    players, xpts = {}, {1: {}}
    for i in range(1, 21):
        players[i] = {"position": 3, "now_cost": 45, "team_id": i % 5}   # all £4.5m
        xpts[1][i] = {"xpts": 0.1 * i, "p_start": 0.2}
    pool = opt._pool(players, xpts, [1], per_pos=2)

    assert 20 in pool, "the best of the equally-priced players should survive the cut"


# --- squad watch ------------------------------------------------------------

@pytest.fixture
def watch_world(monkeypatch):
    """A manager holding three Chelsea midfielders and one poor Ipswich one.

    The best available replacement for the Ipswich player is a *fourth* Chelsea
    midfielder, which no manager is allowed to own. The second best is legal.
    Projections and fixtures are pinned so the test measures the legality of the
    advice, not the accuracy of the model.
    """
    from app import advisor

    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript(db.SCHEMA)
    c.executemany("INSERT INTO team (id,name,short_name) VALUES (?,?,?)",
                  [(1, "Chelsea", "CHE"), (2, "Ipswich", "IPS")])
    #  id  team  role
    #  1-3 CHE   owned, fine
    #  4   IPS   owned, the weak link
    #  5   CHE   best replacement — but would be a fourth Chelsea player
    #  6   IPS   second best replacement — legal
    rows = [(pid, 1000 + pid, f"P{pid}", "F", f"L{pid}", team, 3, 50)
            for pid, team in ((1, 1), (2, 1), (3, 1), (4, 2), (5, 1), (6, 2))]
    c.executemany(
        """INSERT INTO player (id,code,web_name,first_name,second_name,team_id,position,
                               now_cost,updated_at,status) VALUES (?,?,?,?,?,?,?,?,'x','a')""",
        rows)
    c.commit()

    pts = {1: 5.0, 2: 5.0, 3: 5.0, 4: 1.0, 5: 9.0, 6: 6.0}
    monkeypatch.setattr(
        advisor.pj, "project_gw",
        lambda ctx, gw: {pid: {"xpts": v, "p_start": 0.9, "p_cs": 0.3, "n_fixtures": 1}
                         for pid, v in pts.items()})
    monkeypatch.setattr(
        advisor, "fixture_run",
        lambda ctx, team_id, gws: {"games": len(gws), "blanks": 0, "doubles": 0,
                                   "xg_for": 1.5, "xg_against": 1.2})

    ctx = pj.Context()
    ctx.fixtures_by_gw = {g: [] for g in range(1, 11)}
    return c, ctx


def test_squad_watch_never_suggests_a_fourth_player_from_one_club(watch_world):
    """An upgrade that breaks the three-per-club cap is not an upgrade.

    squad_watch checked position, price and availability but never the club cap,
    so it would confidently recommend a transfer the game will not let you make.
    """
    from app import advisor
    conn, ctx = watch_world

    rows = advisor.squad_watch(conn, [1, 2, 3, 4], 1, ctx=ctx, budget=1000)
    flagged = {r["player"]["id"]: r for r in rows}

    assert 4 in flagged, "the weak Ipswich player should be flagged"
    upgrade = flagged[4]["upgrade"]
    assert upgrade is not None, "a legal replacement exists and should be offered"
    assert upgrade["id"] != 5, (
        "player 5 is a fourth Chelsea player — recommending them is an illegal transfer")
    assert upgrade["id"] == 6, "the best *legal* replacement should be offered instead"


def test_squad_watch_allows_a_same_club_swap(watch_world):
    """Replacing a Chelsea player with another Chelsea player keeps the count at three.

    The cap has to be judged with the outgoing player already gone, or a perfectly
    legal like-for-like swap gets refused.
    """
    from app import advisor
    conn, ctx = watch_world

    # Player 3 (CHE, 5.0) is the weak link now; player 5 (CHE, 9.0) replaces them
    # and the squad still holds exactly three Chelsea players.
    rows = advisor.squad_watch(conn, [1, 2, 3, 6], 1, ctx=ctx, budget=1000)
    flagged = {r["player"]["id"]: r for r in rows}

    assert 3 in flagged
    assert flagged[3]["upgrade"] is not None
    assert flagged[3]["upgrade"]["id"] == 5, "a same-club swap is legal and should be offered"


# --- screenshot ingest ------------------------------------------------------

def test_a_hallucinated_player_is_flagged_not_invented(conn):
    """The vision model can return a name that does not exist. It must not be
    silently dropped or silently guessed — either way the manager ends up with a
    squad they did not pick."""
    out = ingest.resolve_screenshot(conn, {"players": [
        {"name": "Cole Palmer", "team": "CHE"},
        {"name": "Ronaldinho", "team": "CHE"},
    ]})
    assert out["count"] == 2, "every read name must be accounted for"
    by_name = {p["raw_name"]: p for p in out["picks"]}
    assert by_name["Ronaldinho"]["player_id"] is None
    assert by_name["Ronaldinho"] in out["unresolved"]


def test_an_ambiguous_name_reaches_the_unresolved_list(conn):
    """Two Palmers with no club to separate them is a question, not an answer."""
    out = ingest.resolve_screenshot(conn, {"players": [{"name": "Palmer"}]})
    assert out["unresolved"], "an ambiguous read must be confirmed by a human"
    assert out["picks"][0]["confidence"] < 0.9


def test_a_malformed_extraction_does_not_crash(conn):
    """A truncated or off-contract model response is a bad day, not an exception."""
    for junk in ({}, {"players": []}, {"players": [{}]}, {"players": [{"name": None}]}):
        out = ingest.resolve_screenshot(conn, junk)
        assert isinstance(out["picks"], list)
        assert out["count"] == len(out["picks"])


def test_duplicates_in_one_screenshot_are_both_reported(conn):
    """The same player read twice would make a 15 that is really a 14."""
    out = ingest.resolve_screenshot(conn, {"players": [
        {"name": "Cole Palmer", "team": "CHE"},
        {"name": "Cole Palmer", "team": "CHE"},
    ]})
    ids = [p["player_id"] for p in out["picks"]]
    assert len(ids) == 2 and ids[0] == ids[1], (
        "the duplicate must survive to the caller — resolve_screenshot reports what "
        "was read, and validate_squad is what rejects an illegal fifteen")
    assert ingest.validate_squad(conn, [i for i in ids if i]) != []


# --- a read screenshot has somewhere to go ----------------------------------
# Reading used to dead-end in a table: nothing called save_squad, so a perfect 15/15 read
# still meant retyping fifteen players into the picker. These cover the server half of
# "Rate my build" / "Add to squad"; the dropdown that fixes a shaky pick lives in the page.

def test_a_pick_that_matched_nothing_cannot_reach_a_squad():
    """A null in player_ids is what the screenshot page sends for an unmatched row.

    int(None) would be a 500. Dropping it leaves a squad of the wrong size, which
    validate_squad already refuses with a message a person can act on.
    """
    from app.main import parse_player_ids
    assert parse_player_ids([1, None, 3]) == [1, 3]
    assert parse_player_ids([1, "2", "", "x", 0, None]) == [1, 2]
    assert parse_player_ids(None) == []


def test_an_armband_is_only_kept_if_that_player_is_in_the_squad():
    """A captain the squad does not contain would be a squad that cannot field one."""
    from app.main import armband
    ids = [1, 2, 3]
    assert armband({"captain_id": 2}, "captain_id", ids) == 2
    assert armband({"captain_id": 99}, "captain_id", ids) is None, "not in the fifteen"
    assert armband({}, "captain_id", ids) is None
    assert armband({"captain_id": None}, "captain_id", ids) is None
    assert armband({"captain_id": "nonsense"}, "captain_id", ids) is None


def test_a_screenshot_squad_is_stored_with_its_source_and_captain(conn):
    """The whole point of the change: a squad that came from an image says so, and the
    armband the image showed survives — save_squad has always accepted it, nothing sent it."""
    from app import main
    conn.execute("INSERT INTO app_user (id,name,created_at) VALUES (1,'tester','x')")
    main.save_squad(conn, 1, 1, [1, 2, 3, 4], source="screenshot",
                    captain_id=3, vice_id=1)
    row = conn.execute("SELECT source, captain_id, vice_id FROM squad").fetchone()
    assert row["source"] == "screenshot"
    assert row["captain_id"] == 3 and row["vice_id"] == 1


def test_the_bench_flags_survive_resolution_so_the_page_can_order_the_save(conn):
    """save_squad numbers slots in the order it is given, so the page sorts starters first.
    That ordering is only readable-cosmetic — pick_xi recomputes the XI — but the flags have
    to reach the caller at all, and before this nothing consumed them."""
    out = ingest.resolve_screenshot(conn, {"players": [
        {"name": "Cole Palmer", "team": "CHE", "is_bench": True},
        {"name": "B.Fernandes", "team": "MUN", "is_captain": True},
    ]})
    by_name = {p["raw_name"]: p for p in out["picks"]}
    assert by_name["Cole Palmer"]["is_bench"] is True
    assert by_name["B.Fernandes"]["is_captain"] is True
    assert by_name["B.Fernandes"]["is_bench"] is False
