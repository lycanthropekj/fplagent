"""Grant or revoke admin on an account.

The oldest account is made admin automatically the first time the schema is
brought up to date, so this is only needed to hand the job to someone else or to
take it back.

    ./.venv/bin/python scripts/set_admin.py <username>          # grant
    ./.venv/bin/python scripts/set_admin.py <username> --revoke # revoke
    ./.venv/bin/python scripts/set_admin.py --list

Admin means one thing: the ability to issue a one-time password reset link for
another account. That is enough to take over anyone's account, so it should be
the person who runs the machine and nobody else.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import db


def main(argv: list[str]) -> int:
    args = argv[1:]
    if not args:
        print(__doc__.strip())
        return 2

    with db.session() as conn:
        if args[0] == "--list":
            for r in conn.execute("SELECT name, is_admin FROM app_user ORDER BY id"):
                print(f"  {r['name']:20} {'admin' if r['is_admin'] else ''}")
            return 0

        username = args[0]
        revoke = "--revoke" in args
        row = conn.execute("SELECT id, name, is_admin FROM app_user WHERE name=?",
                           (username,)).fetchone()
        if not row:
            names = [r["name"] for r in conn.execute("SELECT name FROM app_user ORDER BY name")]
            print(f"no account called {username!r}. accounts: {', '.join(names) or '(none)'}",
                  file=sys.stderr)
            return 1

        if revoke:
            others = conn.execute(
                "SELECT COUNT(*) FROM app_user WHERE is_admin=1 AND id<>?",
                (row["id"],)).fetchone()[0]
            if not others:
                # Otherwise the next locked-out person has no way back in except
                # a terminal on this machine, which is the hole this closes.
                print("that is the only admin — grant it to someone else first.",
                      file=sys.stderr)
                return 1

        conn.execute("UPDATE app_user SET is_admin=? WHERE id=?",
                     (0 if revoke else 1, row["id"]))
        print(f"{row['name']} is {'no longer an admin' if revoke else 'now an admin'}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
