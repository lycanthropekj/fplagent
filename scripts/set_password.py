"""Set a user's password from the machine the app runs on.

There is no password reset flow in the app — no email, no security questions,
nothing to send a link to. That is a deliberate consequence of being LAN-only,
but it means a forgotten password locks someone out permanently, which is what
happened four days before the GW1 deadline. This is the way back in.

    ./.venv/bin/python scripts/set_password.py <username>

The password is asked for interactively and confirmed. It is never taken as an
argument, so it cannot end up in shell history, in the process list, or in a log.
It is never echoed. Only the scrypt hash is stored, exactly as registration
stores it — this script sets a password, it cannot reveal one, and no existing
password can be recovered by any means here.
"""
from __future__ import annotations

import getpass
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import auth, db


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[0])
        print(f"\nusage: {os.path.basename(argv[0])} <username>")
        return 2

    username = argv[1]
    print(f"database: {db.DB_PATH}")
    if not os.path.exists(db.DB_PATH):
        print("no database there — is this the right machine?", file=sys.stderr)
        return 1

    with db.session() as conn:
        row = conn.execute("SELECT id, name FROM app_user WHERE name = ?",
                           (username,)).fetchone()
        if not row:
            # Name the accounts that do exist: this runs on the server by someone
            # who already has the database open, so there is nothing to protect
            # here, and guessing at a typo is worse.
            names = [r["name"] for r in conn.execute("SELECT name FROM app_user ORDER BY name")]
            print(f"no account called {username!r}. accounts: {', '.join(names) or '(none)'}",
                  file=sys.stderr)
            return 1

        print(f"setting a new password for {row['name']} (id {row['id']}).")
        print(f"at least {auth.MIN_PASSWORD} characters. nothing is echoed.")
        first = getpass.getpass("new password: ")
        second = getpass.getpass("again: ")
        if first != second:
            print("those did not match — nothing changed.", file=sys.stderr)
            return 1

        try:
            auth.set_password(conn, row["id"], first)
        except auth.AuthError as e:
            print(f"{e} nothing changed.", file=sys.stderr)
            return 1

        # Failed-login lockouts are keyed on the username and held in the app's
        # memory, not here, so a lockout from guessing survives this. Say so
        # rather than let someone set a password and still be refused.
        auth.clear_failures(row["name"])

    print(f"password updated for {row['name']}.")
    print("if you were locked out by failed attempts, that lockout lives in the "
          "running app — restart it, or wait 5 minutes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
