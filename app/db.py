"""SQLite schema and helpers.

One thing drives the shape of this file: **FPL never re-serves historical
prices or ownership**. `bootstrap-static` only ever shows you *now*. If we do
not snapshot it ourselves, that data is gone forever — and price trajectory is
half of team-value management. So `player_snapshot` is append-only and written
on every sync, and nothing else in here is allowed to overwrite it.
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from typing import Iterator

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "fpl.db")

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS team (
    id              INTEGER PRIMARY KEY,
    name            TEXT NOT NULL,
    short_name      TEXT NOT NULL,
    strength_attack_home  INTEGER,
    strength_attack_away  INTEGER,
    strength_defence_home INTEGER,
    strength_defence_away INTEGER
);

CREATE TABLE IF NOT EXISTS player (
    id              INTEGER PRIMARY KEY,
    code            INTEGER,
    web_name        TEXT NOT NULL,
    first_name      TEXT,
    second_name     TEXT,
    team_id         INTEGER NOT NULL REFERENCES team(id),
    position        INTEGER NOT NULL,      -- 1 GKP, 2 DEF, 3 MID, 4 FWD
    now_cost        INTEGER NOT NULL,      -- tenths of a million
    status          TEXT,                  -- a/d/i/s/u/n
    news            TEXT,
    chance_next     INTEGER,
    pens_order      INTEGER,
    corners_order   INTEGER,
    freekicks_order INTEGER,
    event_points    INTEGER DEFAULT 0,     -- points in the most recent gameweek
    total_points    INTEGER DEFAULT 0,     -- season to date
    form            REAL DEFAULT 0,        -- FPL's own: avg points over ~30 days
    updated_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_player_team ON player(team_id);

-- Append-only time series. The whole point of this app's data layer.
CREATE TABLE IF NOT EXISTS player_snapshot (
    player_id       INTEGER NOT NULL REFERENCES player(id),
    captured_at     TEXT NOT NULL,
    gw              INTEGER,
    now_cost        INTEGER NOT NULL,
    selected_by     REAL,
    form            REAL,
    total_points    INTEGER,
    transfers_in_event  INTEGER,
    transfers_out_event INTEGER,
    PRIMARY KEY (player_id, captured_at)
);

CREATE TABLE IF NOT EXISTS player_season (
    player_code     INTEGER NOT NULL,
    season_name     TEXT NOT NULL,
    minutes         INTEGER, starts INTEGER, total_points INTEGER,
    goals_scored    INTEGER, assists INTEGER, clean_sheets INTEGER,
    goals_conceded  INTEGER, saves INTEGER, bonus INTEGER, bps INTEGER,
    yellow_cards    INTEGER, red_cards INTEGER,
    expected_goals  REAL, expected_assists REAL, expected_goals_conceded REAL,
    defensive_contribution REAL,
    start_cost      INTEGER, end_cost INTEGER,
    PRIMARY KEY (player_code, season_name)
);

CREATE TABLE IF NOT EXISTS player_gw (
    player_id       INTEGER NOT NULL REFERENCES player(id),
    gw              INTEGER NOT NULL,
    fixture_id      INTEGER,
    minutes         INTEGER, total_points INTEGER,
    goals_scored    INTEGER, assists INTEGER, clean_sheets INTEGER,
    goals_conceded  INTEGER, saves INTEGER, bonus INTEGER, bps INTEGER,
    expected_goals  REAL, expected_assists REAL, expected_goals_conceded REAL,
    defensive_contribution REAL,
    was_home        INTEGER, opponent_team INTEGER,
    PRIMARY KEY (player_id, gw, fixture_id)
);

CREATE TABLE IF NOT EXISTS fixture (
    id              INTEGER PRIMARY KEY,
    gw              INTEGER,
    kickoff_time    TEXT,
    team_h          INTEGER NOT NULL,
    team_a          INTEGER NOT NULL,
    team_h_difficulty INTEGER,
    team_a_difficulty INTEGER,
    team_h_score    INTEGER,
    team_a_score    INTEGER,
    finished        INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_fixture_gw ON fixture(gw);

CREATE TABLE IF NOT EXISTS gameweek (
    id              INTEGER PRIMARY KEY,
    name            TEXT,
    deadline_time   TEXT,
    is_current      INTEGER DEFAULT 0,
    is_next         INTEGER DEFAULT 0,
    finished        INTEGER DEFAULT 0
);

-- --- office users and their squads --------------------------------------

CREATE TABLE IF NOT EXISTS app_user (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT NOT NULL UNIQUE,
    password_hash   TEXT,                  -- scrypt; null only for pre-auth rows
    manager_id      INTEGER,               -- FPL entry id, optional
    manager_name    TEXT,                  -- real name, echoed back to confirm the id
    manager_team_name TEXT,
    last_sync       TEXT,
    created_at      TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_app_user_name_ci ON app_user(LOWER(name));

-- Auto-pulled season record, one row per gameweek per manager.
CREATE TABLE IF NOT EXISTS manager_gw (
    user_id         INTEGER NOT NULL REFERENCES app_user(id) ON DELETE CASCADE,
    gw              INTEGER NOT NULL,
    points          INTEGER,
    total_points    INTEGER,
    overall_rank    INTEGER,
    gw_rank         INTEGER,
    bank            INTEGER,
    team_value      INTEGER,
    transfers       INTEGER,
    transfer_cost   INTEGER,
    bench_points    INTEGER,
    chip            TEXT,
    synced_at       TEXT,
    PRIMARY KEY (user_id, gw)
);

CREATE TABLE IF NOT EXISTS squad (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id         INTEGER NOT NULL REFERENCES app_user(id) ON DELETE CASCADE,
    gw              INTEGER NOT NULL,
    source          TEXT NOT NULL,         -- 'form' | 'screenshot' | 'manager_id'
    bank            INTEGER NOT NULL DEFAULT 0,     -- tenths
    free_transfers  INTEGER NOT NULL DEFAULT 1,
    chip            TEXT,                  -- chip already played this GW
    captain_id      INTEGER,
    vice_id         INTEGER,
    created_at      TEXT NOT NULL,
    UNIQUE (user_id, gw)
);

CREATE TABLE IF NOT EXISTS squad_pick (
    squad_id        INTEGER NOT NULL REFERENCES squad(id) ON DELETE CASCADE,
    player_id       INTEGER NOT NULL REFERENCES player(id),
    slot            INTEGER NOT NULL,      -- 1-11 starting XI, 12-15 bench order
    purchase_cost   INTEGER,               -- tenths; what they paid, for sell-value
    PRIMARY KEY (squad_id, player_id)
);

CREATE TABLE IF NOT EXISTS chip_used (
    user_id         INTEGER NOT NULL REFERENCES app_user(id) ON DELETE CASCADE,
    chip            TEXT NOT NULL,
    gw              INTEGER NOT NULL,
    PRIMARY KEY (user_id, chip, gw)
);

-- --- archived past seasons, for backtesting ------------------------------
-- Player ids are reassigned every season, so these are keyed on (season,
-- element) and carry `code`, which is stable across seasons, for joining a
-- player's history together.

CREATE TABLE IF NOT EXISTS hist_player (
    season          TEXT NOT NULL,
    element         INTEGER NOT NULL,
    code            INTEGER,
    web_name        TEXT,
    position        INTEGER,
    team_name       TEXT,
    PRIMARY KEY (season, element)
);
CREATE INDEX IF NOT EXISTS idx_hist_player_code ON hist_player(code);

CREATE TABLE IF NOT EXISTS hist_gw (
    season          TEXT NOT NULL,
    element         INTEGER NOT NULL,
    gw              INTEGER NOT NULL,
    fixture         INTEGER NOT NULL,
    total_points    INTEGER,
    xp              REAL,               -- FPL's own expected points: the baseline to beat
    value           INTEGER,            -- price at the time, in tenths
    minutes         INTEGER, starts INTEGER,
    goals_scored    INTEGER, assists INTEGER, clean_sheets INTEGER,
    goals_conceded  INTEGER, saves INTEGER, bonus INTEGER, bps INTEGER,
    yellow_cards    INTEGER, red_cards INTEGER,
    expected_goals  REAL, expected_assists REAL, expected_goals_conceded REAL,
    defensive_contribution REAL,
    was_home        INTEGER, opponent_team INTEGER, team_name TEXT,
    PRIMARY KEY (season, element, gw, fixture)
);
CREATE INDEX IF NOT EXISTS idx_hist_gw_season_gw ON hist_gw(season, gw);
CREATE INDEX IF NOT EXISTS idx_hist_gw_element ON hist_gw(season, element);

CREATE TABLE IF NOT EXISTS backtest_run (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    season          TEXT NOT NULL,
    model_version   TEXT NOT NULL,
    from_gw         INTEGER, to_gw INTEGER,
    metrics_json    TEXT,
    created_at      TEXT NOT NULL
);

-- Squads already offered to someone. Kept so a later manager can be given a
-- demonstrably different fifteen — two colleagues clicking the same button and
-- getting the same team makes a mini-league pointless.
CREATE TABLE IF NOT EXISTS suggested_squad (
    user_id         INTEGER NOT NULL REFERENCES app_user(id) ON DELETE CASCADE,
    gw              INTEGER NOT NULL,
    player_ids      TEXT NOT NULL,      -- JSON list
    created_at      TEXT NOT NULL,
    PRIMARY KEY (user_id, gw)
);

-- --- model output --------------------------------------------------------

CREATE TABLE IF NOT EXISTS projection (
    player_id       INTEGER NOT NULL REFERENCES player(id),
    gw              INTEGER NOT NULL,
    model_version   TEXT NOT NULL,
    xpts            REAL NOT NULL,
    p_start         REAL,
    xmins           REAL,
    xgoals          REAL,
    xassists        REAL,
    p_cs            REAL,
    xdefcon         REAL,
    xbonus          REAL,
    xsaves          REAL,
    computed_at     TEXT NOT NULL,
    PRIMARY KEY (player_id, gw, model_version)
);
CREATE INDEX IF NOT EXISTS idx_projection_gw ON projection(gw, model_version);

-- One-time password reset links, issued by an admin.
--
-- The token itself is never stored — only its hash — so a copy of this database
-- does not hand anyone a working link into another person's account. Same
-- reasoning as passwords: what is kept has to be useless if it leaks.
CREATE TABLE IF NOT EXISTS password_reset (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    token_hash      TEXT NOT NULL UNIQUE,
    user_id         INTEGER NOT NULL REFERENCES app_user(id),
    issued_by       INTEGER NOT NULL REFERENCES app_user(id),
    created_at      TEXT NOT NULL,
    expires_at      TEXT NOT NULL,
    used_at         TEXT
);
CREATE INDEX IF NOT EXISTS idx_password_reset_user ON password_reset(user_id);
"""


def connect(path: str = DB_PATH) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


@contextmanager
def session(path: str = DB_PATH) -> Iterator[sqlite3.Connection]:
    conn = connect(path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# Columns added after the first release. `CREATE TABLE IF NOT EXISTS` silently
# does nothing on an existing table, so new columns have to be added explicitly
# or the app starts against a database missing half of them.
MIGRATIONS: list[tuple[str, str, str]] = [
    ("player", "event_points", "INTEGER DEFAULT 0"),
    ("player", "total_points", "INTEGER DEFAULT 0"),
    ("player", "form", "REAL DEFAULT 0"),
    ("app_user", "password_hash", "TEXT"),
    ("app_user", "manager_name", "TEXT"),
    ("app_user", "manager_team_name", "TEXT"),
    ("app_user", "last_sync", "TEXT"),
    ("app_user", "is_admin", "INTEGER DEFAULT 0"),
]


def migrate(conn: sqlite3.Connection) -> list[str]:
    """Add any columns missing from an older database. Idempotent."""
    applied = []
    for table, column, decl in MIGRATIONS:
        exists = conn.execute(f"SELECT COUNT(*) FROM pragma_table_info('{table}') "
                              f"WHERE name=?", (column,)).fetchone()[0]
        if not exists:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
            applied.append(f"{table}.{column}")
    return applied


def migrate_all(path: str = DB_PATH) -> list[str]:
    """Create anything missing and add any new columns. Safe to call on boot.

    `CREATE TABLE IF NOT EXISTS` covers new tables and `migrate` covers new
    columns, so this is the one call that makes an existing database match the
    code. Both halves are idempotent; running it on an already-current database
    does nothing and returns an empty list.
    """
    with session(path) as conn:
        conn.executescript(SCHEMA)
        applied = migrate(conn)
        applied += bootstrap_admin(conn)
        return applied


def bootstrap_admin(conn: sqlite3.Connection) -> list[str]:
    """Make sure somebody can issue password resets.

    Registration is self-service and there is no other way to become an admin,
    so without this the very first deploy has an admin page nobody can open. The
    oldest account gets it — whoever set the thing up. Once any admin exists this
    does nothing, so it cannot quietly re-promote someone who was demoted on
    purpose. Use scripts/set_admin.py to change it.
    """
    if conn.execute("SELECT COUNT(*) FROM app_user WHERE is_admin=1").fetchone()[0]:
        return []
    row = conn.execute("SELECT id, name FROM app_user ORDER BY id LIMIT 1").fetchone()
    if not row:
        return []
    conn.execute("UPDATE app_user SET is_admin=1 WHERE id=?", (row["id"],))
    return [f"made {row['name']} an admin (first account)"]


def init(path: str = DB_PATH) -> None:
    for change in migrate_all(path):
        print(f"  migrated: added {change}")


if __name__ == "__main__":
    init()
    print(f"initialised {DB_PATH}")
