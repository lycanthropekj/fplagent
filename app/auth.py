"""Self-service accounts: registration, login, sessions.

Anyone on the office network can create their own account. That makes this the
only part of the app where getting it wrong has consequences beyond a bad
transfer, so:

- Passwords are hashed with scrypt and a per-user random salt. Nothing anywhere
  stores or logs a plaintext password, and a database copy leaks nothing usable.
- Password comparison is constant-time, so a stolen database cannot be attacked
  by timing the login endpoint.
- Failed logins are throttled per username. Without it, a LAN of colleagues is
  a LAN of people who could brute-force each other's four-character passwords.
- The session secret is generated once and persisted at 0600. Regenerating it
  on every restart would silently log everyone out each time the service
  restarts, which looks like a bug and gets reported as one.

This is still deliberately modest: LAN-only, no email verification, no password
reset flow. The threat model is a curious colleague, not an attacker.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import time
from datetime import datetime, timedelta, timezone

SECRET_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "data", "session_secret")

# scrypt parameters. n=16384 costs roughly 100ms per hash here — slow enough to
# make guessing expensive, fast enough that nobody notices logging in.
SCRYPT_N, SCRYPT_R, SCRYPT_P = 16384, 8, 1
SALT_BYTES = 16
KEY_LEN = 32

# Two characters is enough — plenty of people go by initials, and the username
# is not the security boundary here. The password is.
USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{2,32}$")
MIN_PASSWORD = 8

# Login throttling, in memory. A restart clears it, which is an acceptable
# trade for not needing a table; the window is short enough to still bite.
MAX_ATTEMPTS = 8
LOCKOUT_SECONDS = 300
_attempts: dict[str, list[float]] = {}


class AuthError(Exception):
    """Raised for anything the user should see as a login/registration failure."""


def get_secret() -> str:
    """Load the session signing key, creating it once on first run."""
    os.makedirs(os.path.dirname(SECRET_PATH), exist_ok=True)
    if os.path.exists(SECRET_PATH):
        with open(SECRET_PATH, "r", encoding="utf-8") as fh:
            val = fh.read().strip()
        if val:
            return val
    val = secrets.token_urlsafe(48)
    # Write 0600 from the start rather than creating world-readable then fixing.
    fd = os.open(SECRET_PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(val)
    return val


# --- cross-site request forgery ---------------------------------------------

# Kept per session rather than derived from the user id, so logging out and back
# in invalidates any token an old page still holds.
CSRF_KEY = "csrf"


def csrf_token(session) -> str:
    """This session's CSRF token, minted the first time a page asks for it.

    Anonymous visitors get one too: the login and registration forms are exactly
    the ones worth forging, and they are submitted before any account exists.
    """
    token = session.get(CSRF_KEY)
    if not token:
        token = secrets.token_urlsafe(32)
        session[CSRF_KEY] = token
    return token


def csrf_ok(session, supplied: str | None) -> bool:
    """Constant-time check, and False rather than an exception on anything odd."""
    expected = session.get(CSRF_KEY)
    if not expected or not supplied:
        return False
    return hmac.compare_digest(str(expected), str(supplied))


# --- passwords --------------------------------------------------------------

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(SALT_BYTES)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt,
                        n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=KEY_LEN)
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """Constant-time check. Returns False rather than raising on junk input."""
    if not stored:
        return False
    try:
        scheme, n, r, p, salt_hex, hash_hex = stored.split("$")
        if scheme != "scrypt":
            return False
        dk = hashlib.scrypt(password.encode("utf-8"), salt=bytes.fromhex(salt_hex),
                            n=int(n), r=int(r), p=int(p), dklen=len(hash_hex) // 2)
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(dk.hex(), hash_hex)


# --- throttling -------------------------------------------------------------

def _prune(key: str) -> list[float]:
    now = time.time()
    hits = [t for t in _attempts.get(key, []) if now - t < LOCKOUT_SECONDS]
    _attempts[key] = hits
    return hits


def is_locked(username: str) -> int:
    """Seconds remaining on a lockout, or 0 if the account can be tried."""
    hits = _prune(username.lower())
    if len(hits) < MAX_ATTEMPTS:
        return 0
    return int(LOCKOUT_SECONDS - (time.time() - min(hits))) or 1


def record_failure(username: str) -> None:
    _attempts.setdefault(username.lower(), []).append(time.time())


def clear_failures(username: str) -> None:
    _attempts.pop(username.lower(), None)


# --- registration and login -------------------------------------------------

def validate_credentials(username: str, password: str) -> None:
    if not USERNAME_RE.match(username or ""):
        raise AuthError("Username must be 2-32 characters: letters, numbers, . _ or - only.")
    if len(password or "") < MIN_PASSWORD:
        raise AuthError(f"Password must be at least {MIN_PASSWORD} characters.")


def register(conn: sqlite3.Connection, username: str, password: str,
             manager_id: int | None = None) -> int:
    username = (username or "").strip()
    validate_credentials(username, password)
    existing = conn.execute(
        "SELECT id FROM app_user WHERE LOWER(name)=LOWER(?)", (username,)).fetchone()
    if existing:
        raise AuthError("That username is already taken.")
    return conn.execute(
        """INSERT INTO app_user (name, password_hash, manager_id, created_at)
           VALUES (?,?,?,?)""",
        (username, hash_password(password), manager_id,
         datetime.now(timezone.utc).isoformat(timespec="seconds"))).lastrowid


def authenticate(conn: sqlite3.Connection, username: str, password: str) -> sqlite3.Row:
    username = (username or "").strip()
    wait = is_locked(username)
    if wait:
        raise AuthError(f"Too many failed attempts. Try again in {wait} seconds.")

    row = conn.execute(
        "SELECT * FROM app_user WHERE LOWER(name)=LOWER(?)", (username,)).fetchone()
    # Hash even when the user does not exist, so a missing account and a wrong
    # password take the same time and cannot be told apart.
    stored = row["password_hash"] if row and row["password_hash"] else hash_password("x")
    ok = verify_password(password, stored)

    if not row or not ok:
        record_failure(username)
        raise AuthError("Wrong username or password.")
    clear_failures(username)
    return row


def set_password(conn: sqlite3.Connection, user_id: int, new_password: str) -> None:
    if len(new_password or "") < MIN_PASSWORD:
        raise AuthError(f"Password must be at least {MIN_PASSWORD} characters.")
    conn.execute("UPDATE app_user SET password_hash=? WHERE id=?",
                 (hash_password(new_password), user_id))
    # Any outstanding reset link for this person is now moot, and a link that
    # still works after the password has changed is a spare key left under the
    # mat. Spend them all.
    conn.execute("UPDATE password_reset SET used_at=? WHERE user_id=? AND used_at IS NULL",
                 (_now(), user_id))


# --- one-time password resets -----------------------------------------------

# Long enough not to be guessed, short-lived enough that a link left in a chat
# window stops working before anyone thinks to try it.
RESET_TTL_MINUTES = 30


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _token_hash(token: str) -> str:
    """Tokens are stored hashed, exactly like passwords.

    A reset link is a temporary password. Keeping the plaintext would mean a copy
    of the database — or a backup, of which there are eleven — hands someone a
    working way into another person's account.
    """
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def issue_reset(conn: sqlite3.Connection, user_id: int, issued_by: int) -> str:
    """Create a single-use reset token and return it. Only the hash is stored."""
    token = secrets.token_urlsafe(32)
    expires = datetime.now(timezone.utc) + timedelta(minutes=RESET_TTL_MINUTES)
    conn.execute(
        """INSERT INTO password_reset (token_hash,user_id,issued_by,created_at,expires_at)
           VALUES (?,?,?,?,?)""",
        (_token_hash(token), user_id, issued_by, _now(),
         expires.isoformat(timespec="seconds")))
    return token


def check_reset(conn: sqlite3.Connection, token: str) -> sqlite3.Row:
    """The account a token is good for, or AuthError saying why it is not.

    Deliberately one message for every failure. Distinguishing "expired" from
    "already used" from "never existed" tells someone probing which of their
    guesses was closest.
    """
    row = conn.execute(
        """SELECT r.*, u.name FROM password_reset r JOIN app_user u ON u.id = r.user_id
            WHERE r.token_hash = ?""", (_token_hash(token or ""),)).fetchone()
    if not row or row["used_at"] or row["expires_at"] < _now():
        raise AuthError("That reset link is not valid any more. Ask for a new one.")
    return row


def spend_reset(conn: sqlite3.Connection, token: str, new_password: str) -> sqlite3.Row:
    """Set the password the token is for, and burn the token. One transaction."""
    row = check_reset(conn, token)
    set_password(conn, row["user_id"], new_password)     # also marks it used
    clear_failures(row["name"])
    return row
