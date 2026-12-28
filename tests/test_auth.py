"""Tests for accounts, sessions and access control.

Auth failures are the kind that look fine until they aren't, so these assert on
the properties that matter rather than on "did it return 200": that a password
is never recoverable from storage, that a wrong one is rejected, that guessing
is throttled, and above all that one colleague cannot reach another's squad.
"""
from __future__ import annotations

import os
import sqlite3
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import auth, db


@pytest.fixture(autouse=True)
def _clear_throttle():
    auth._attempts.clear()
    yield
    auth._attempts.clear()


@pytest.fixture
def conn():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript(db.SCHEMA)
    c.commit()
    return c


# --- password storage -------------------------------------------------------

def test_password_is_not_recoverable_from_storage():
    stored = auth.hash_password("correct horse battery staple")
    assert "correct horse" not in stored
    assert stored.startswith("scrypt$")
    assert auth.verify_password("correct horse battery staple", stored)
    assert not auth.verify_password("Correct horse battery staple", stored)


def test_same_password_hashes_differently_each_time():
    """Per-user salt. Identical hashes would reveal who shares a password."""
    a = auth.hash_password("same-password")
    b = auth.hash_password("same-password")
    assert a != b
    assert auth.verify_password("same-password", a)
    assert auth.verify_password("same-password", b)


def test_verify_rejects_malformed_records_instead_of_crashing():
    for junk in ("", "not-a-hash", "scrypt$bad", "md5$1$2$3$4$5", None):
        assert auth.verify_password("anything", junk) is False


# --- registration -----------------------------------------------------------

def test_register_and_authenticate(conn):
    uid = auth.register(conn, "priya", "a-good-password")
    row = auth.authenticate(conn, "priya", "a-good-password")
    assert row["id"] == uid


def test_usernames_are_case_insensitively_unique(conn):
    auth.register(conn, "Priya", "a-good-password")
    with pytest.raises(auth.AuthError, match="already taken"):
        auth.register(conn, "priya", "different-password")
    # ...and you can still log in with either casing.
    assert auth.authenticate(conn, "PRIYA", "a-good-password")["name"] == "Priya"


def test_weak_credentials_are_refused(conn):
    with pytest.raises(auth.AuthError, match="at least 8"):
        auth.register(conn, "someone", "short")
    with pytest.raises(auth.AuthError, match="2-32 characters"):
        auth.register(conn, "x", "a-good-password")
    with pytest.raises(auth.AuthError, match="2-32 characters"):
        auth.register(conn, "bad name!", "a-good-password")


def test_wrong_password_is_rejected(conn):
    auth.register(conn, "priya", "a-good-password")
    with pytest.raises(auth.AuthError, match="Wrong username or password"):
        auth.authenticate(conn, "priya", "not-the-password")


def test_unknown_user_and_wrong_password_are_indistinguishable(conn):
    """Different messages would let anyone enumerate who has an account."""
    auth.register(conn, "priya", "a-good-password")
    with pytest.raises(auth.AuthError) as a:
        auth.authenticate(conn, "priya", "wrong-password")
    auth._attempts.clear()
    with pytest.raises(auth.AuthError) as b:
        auth.authenticate(conn, "ghost", "wrong-password")
    assert str(a.value) == str(b.value)


def test_passwordless_legacy_row_cannot_log_in(conn):
    """Rows predating auth have a null hash and must never be a way in."""
    conn.execute("INSERT INTO app_user (name, created_at) VALUES ('legacy','x')")
    conn.commit()
    with pytest.raises(auth.AuthError):
        auth.authenticate(conn, "legacy", "")
    with pytest.raises(auth.AuthError):
        auth.authenticate(conn, "legacy", "anything")


# --- throttling -------------------------------------------------------------

def test_repeated_failures_lock_the_account(conn):
    auth.register(conn, "priya", "a-good-password")
    for _ in range(auth.MAX_ATTEMPTS):
        with pytest.raises(auth.AuthError):
            auth.authenticate(conn, "priya", "wrong")
    assert auth.is_locked("priya") > 0
    # Even the right password is refused while locked — that is the point.
    with pytest.raises(auth.AuthError, match="Too many failed attempts"):
        auth.authenticate(conn, "priya", "a-good-password")


def test_successful_login_clears_the_failure_count(conn):
    auth.register(conn, "priya", "a-good-password")
    for _ in range(auth.MAX_ATTEMPTS - 1):
        with pytest.raises(auth.AuthError):
            auth.authenticate(conn, "priya", "wrong")
    auth.authenticate(conn, "priya", "a-good-password")
    assert auth.is_locked("priya") == 0


def test_lockout_is_per_username(conn):
    auth.register(conn, "priya", "a-good-password")
    auth.register(conn, "sam", "another-password")
    for _ in range(auth.MAX_ATTEMPTS):
        with pytest.raises(auth.AuthError):
            auth.authenticate(conn, "priya", "wrong")
    assert auth.is_locked("sam") == 0
    assert auth.authenticate(conn, "sam", "another-password")["name"] == "sam"


# --- password change --------------------------------------------------------

def test_password_change_invalidates_the_old_one(conn):
    uid = auth.register(conn, "priya", "a-good-password")
    auth.set_password(conn, uid, "a-brand-new-password")
    conn.commit()
    with pytest.raises(auth.AuthError):
        auth.authenticate(conn, "priya", "a-good-password")
    assert auth.authenticate(conn, "priya", "a-brand-new-password")["id"] == uid


def test_password_change_enforces_minimum_length(conn):
    uid = auth.register(conn, "priya", "a-good-password")
    with pytest.raises(auth.AuthError, match="at least 8"):
        auth.set_password(conn, uid, "tiny")


# --- session secret ---------------------------------------------------------

def test_session_secret_is_stable_and_private(tmp_path, monkeypatch):
    """A secret regenerated per restart logs the whole office out on every
    deploy, which gets reported as a bug rather than recognised as one."""
    path = tmp_path / "session_secret"
    monkeypatch.setattr(auth, "SECRET_PATH", str(path))
    first = auth.get_secret()
    assert auth.get_secret() == first, "secret must persist across calls"
    assert len(first) >= 32
    assert oct(os.stat(path).st_mode)[-3:] == "600", "secret must not be world-readable"
