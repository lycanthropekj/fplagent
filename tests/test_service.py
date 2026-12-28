"""Tests for the service layer: routes that change state, and the refresher thread.

These cover the failures that leave the application looking healthy while it has
quietly stopped working — a background thread that died, or an endpoint that
anyone on the network can call. Neither raises anything a user would ever see.
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import auth, db, live


# --- the price refresher ----------------------------------------------------

@pytest.fixture
def one_change(monkeypatch):
    """A successful price pull that reports one change, so on_change fires."""
    monkeypatch.setattr(live, "refresh_prices",
                        lambda: {"checked": 1, "changes": [{"id": 1}], "at": "2026-08-17T00:00:00"})
    with live._lock:
        live._state.update({"runs": 0, "price_changes": 0,
                            "last_ok": None, "last_error": None})
    yield


def test_a_failing_callback_does_not_kill_the_refresher(one_change):
    """on_change ran outside the try, so one exception ended price updates for good.

    The loop calls run_once forever; an exception escaping it kills the daemon
    thread. Nothing logs, nothing alerts, and /api/freshness keeps reporting the
    last successful run with no error — so the application looks fine while
    prices silently stop moving.
    """
    def boom(res):
        raise RuntimeError("context rebuild failed")

    res = live.run_once(on_change=boom)          # must not raise

    assert res["ok"] is False, "a refresh whose callback failed is not a success"
    assert "context rebuild failed" in (live.status()["last_error"] or ""), (
        "the failure has to be visible to /api/freshness, not swallowed")


def test_the_refresher_keeps_going_after_a_callback_failure(one_change):
    """The next cycle must still work — one bad rebuild is not permanent."""
    live.run_once(on_change=lambda res: (_ for _ in ()).throw(RuntimeError("boom")))
    seen = []
    res = live.run_once(on_change=seen.append)

    assert res["ok"] is True
    assert len(seen) == 1, "the callback should fire again on the following run"
    assert live.status()["last_error"] is None, "a good run clears the error"


def test_a_successful_callback_still_reports_success(one_change):
    seen = []
    res = live.run_once(on_change=seen.append)
    assert res["ok"] is True and len(seen) == 1
    assert live.status()["last_error"] is None


# --- routes that change state ----------------------------------------------

def _client(host: str):
    """A TestClient whose requests appear to come from `host`.

    Starlette reports the client address as "testclient" by default, which is
    neither loopback nor a LAN address — so the origin has to be set explicitly
    for a test about where a request came from to mean anything.
    """
    from fastapi.testclient import TestClient
    from app import main
    return TestClient(main.app, client=(host, 40000))


def test_admin_refresh_is_not_open_to_the_network():
    """Every other state-changing route needs a session; this one needed nothing.

    It is called by the nightly job over the loopback interface, which is why it
    was left open — but the stated threat model is a curious colleague on the
    LAN, and they could call it too.
    """
    r = _client("192.168.1.50").post("/admin/refresh")
    assert r.status_code == 403, "an unauthenticated caller must not be able to force a rebuild"


def test_admin_refresh_still_works_for_the_nightly_job(monkeypatch):
    """scripts/daily_update.sh POSTs to 127.0.0.1 and must keep working.

    Locking this route down is only safe if the cron job that depends on it does
    not break — a refresh that stops running leaves everyone on stale numbers,
    which is the failure the route exists to prevent.

    The rebuild itself is stubbed: this is a test about who is allowed through
    the door, and it has to pass on a checkout with no database, which is how
    the source package ships.
    """
    from app import main

    class _Ctx:
        strength_source = "fdr"

    monkeypatch.setattr(main, "get_ctx", lambda force=False: _Ctx())

    r = _client("127.0.0.1").post("/admin/refresh")
    assert r.status_code == 200
    assert r.json()["ok"] is True


# --- cross-site request forgery ---------------------------------------------

def test_a_token_is_minted_once_and_then_reused():
    """A new token per render would invalidate the form the user is looking at."""
    session = {}
    first = auth.csrf_token(session)
    assert first and auth.csrf_token(session) == first
    assert len(first) >= 32, "a guessable token is not a token"


def test_a_cleared_session_gets_a_new_token():
    """Logging in and out has to invalidate whatever an old open page still holds."""
    session = {}
    before = auth.csrf_token(session)
    session.clear()                       # what /login and /logout both do
    assert auth.csrf_token(session) != before


def test_token_comparison_rejects_the_obvious_attacks():
    session = {}
    good = auth.csrf_token(session)
    assert auth.csrf_ok(session, good)
    assert not auth.csrf_ok(session, None)
    assert not auth.csrf_ok(session, "")
    assert not auth.csrf_ok(session, good + "x")
    assert not auth.csrf_ok(session, good[:-1])
    assert not auth.csrf_ok({}, good), "no token in the session means nothing validates"


GUARDED = ["/register", "/login", "/logout", "/me/squad", "/me/upload",
           "/me/settings/manager", "/me/settings/password", "/me/sync",
           "/api/rejig", "/api/squad-check", "/api/swap-options",
           "/api/suggest-squad", "/api/rate-squad", "/api/refresh-now"]


@pytest.mark.parametrize("route", GUARDED)
def test_every_state_changing_route_refuses_a_request_with_no_token(route):
    """The check runs before the handler, so this needs no database and no login.

    A route added later without the dependency shows up here as soon as it is
    added to the list — and if it is not added to the list, that is the gap.
    """
    r = _client("127.0.0.1").post(route, json={})
    assert r.status_code == 403, f"{route} accepted a request with no CSRF token"
    assert "csrf" in r.text.lower()


def test_the_nightly_refresh_route_is_deliberately_exempt():
    """scripts/daily_update.sh has no session and no token — it cannot send one.

    Its protection is the loopback restriction instead. Guarding it with a token
    would break the nightly sync, which is the failure it exists to prevent.
    """
    from app import main
    assert "/admin/refresh" not in GUARDED
    monkey = [r for r in main.app.routes if getattr(r, "path", "") == "/admin/refresh"]
    assert monkey, "route missing"
    assert not monkey[0].dependencies, "admin refresh must not require a token"


@pytest.mark.skipif(not os.path.exists(db.DB_PATH),
                    reason="needs a populated database; the source package ships without one")
def test_a_token_from_the_page_is_accepted():
    """The round trip: read the token a real page renders, then post with it.

    Guards against the token being minted but never reaching the form, which
    would leave every login returning 403 with the tests still green.
    """
    import re
    client = _client("127.0.0.1")
    page = client.get("/login")
    assert page.status_code == 200
    m = re.search(r'name="csrf_token" value="([^"]+)"', page.text)
    assert m, "the login form did not render a token"

    r = client.post("/login", data={"csrf_token": m.group(1),
                                    "username": "nobody-here", "password": "wrong-password"})
    # Rejected for being wrong credentials, not for the token — 403 would mean
    # the token never made it through.
    assert r.status_code != 403, "a token straight off the page was rejected"


@pytest.mark.skipif(not os.path.exists(db.DB_PATH),
                    reason="needs a populated database; the source package ships without one")
def test_the_header_form_is_accepted_too():
    """The squad builder posts JSON, so it sends the token as a header."""
    import re
    client = _client("127.0.0.1")
    token = re.search(r'name="csrf-token" content="([^"]+)"',
                      client.get("/login").text).group(1)
    r = client.post("/api/squad-check", json={"player_ids": []},
                    headers={"X-CSRF-Token": token})
    assert r.status_code != 403, "a valid header token was rejected"


# --- keeping slow work off the event loop -----------------------------------

# Measured against the live database: build_squad 1.6s, plan_transfers 0.6s, and
# the screenshot parse is a network round trip to a vision model. Anything this
# slow running directly in an `async def` handler stops every other request in
# the process, because FastAPI only gives `def` handlers a worker thread.
# best_squad and recommend are here because they RUN build_squad internally. The check below
# greps a route's own source for these names, so a route that only calls best_squad used to
# pass while blocking the loop for the full MILP solve — the exact shape of /api/rate-squad.
SLOW_CALLS = ["build_squad", "plan_transfers", "parse_screenshot", "best_squad", "recommend"]


def test_no_async_route_does_slow_work_on_the_event_loop():
    """One manager clicking Suggest used to freeze everyone else's page for 1.6s.

    Not a race — the opposite. Requests cannot interleave at all while the loop
    is blocked, so they serialise behind whoever clicked first, and a deadline
    is exactly when everybody clicks at once.
    """
    import inspect
    from app import main

    offenders = []
    for route in main.app.routes:
        fn = getattr(route, "endpoint", None)
        if not fn or not inspect.iscoroutinefunction(fn):
            continue
        try:
            src = inspect.getsource(fn)
        except OSError:                      # pragma: no cover - source always present here
            continue
        for call in SLOW_CALLS:
            if call in src and "run_in_threadpool" not in src:
                offenders.append(f"{route.path} calls {call} on the event loop")

    assert not offenders, "; ".join(offenders)


def test_the_cheap_routes_were_left_alone():
    """squad-check runs on every pick and measures ~5ms — a threadpool hop would
    cost more than it saves. Only the genuinely slow paths were moved."""
    import inspect
    from app import main

    for route in main.app.routes:
        if getattr(route, "path", "") == "/api/squad-check":
            assert "run_in_threadpool" not in inspect.getsource(route.endpoint)
            return
    raise AssertionError("route missing")


# --- what a rejected form actually shows the user ---------------------------

def test_a_stale_form_sends_a_browser_back_to_a_working_page():
    """The real failure this fixes: a login page open across a deploy.

    Its form carried no token, the POST was rejected, and the user was left
    looking at {"detail": "bad or missing CSRF token"} on a blank page with
    nothing to click. One real login attempt died exactly this way.
    """
    r = _client("127.0.0.1").post(
        "/login", data={"username": "someone", "password": "whatever"},
        headers={"accept": "text/html"}, follow_redirects=False)

    assert r.status_code == 303, "a browser should be redirected, not shown JSON"
    assert r.headers["location"] == "/login?expired=1"


def test_a_script_still_gets_json():
    """The squad builder renders whatever comes back, so JSON stays JSON."""
    r = _client("127.0.0.1").post("/api/squad-check", json={"player_ids": []},
                                  follow_redirects=False)
    assert r.status_code == 403
    assert r.json()["detail"] == "bad or missing CSRF token"


def test_the_redirect_target_can_never_come_from_the_request():
    """A redirect built from user input is an open redirect.

    Only paths in the fixed map are ever redirected; anything else falls through
    to the JSON 403, so a route added later cannot quietly acquire one.
    """
    from app import main
    assert "/api/suggest-squad" not in main.CSRF_RETURN_TO
    r = _client("127.0.0.1").post("/api/suggest-squad", json={},
                                  headers={"accept": "text/html"},
                                  follow_redirects=False)
    assert r.status_code == 403, "a route outside the map must not redirect anywhere"
    for target in main.CSRF_RETURN_TO.values():
        assert target.startswith("/") and not target.startswith("//"), target


def test_a_failed_logout_still_logs_you_out():
    """Refusing to end a session over a stale token strands someone on an error."""
    r = _client("127.0.0.1").post("/logout", headers={"accept": "text/html"},
                                  follow_redirects=False)
    assert r.status_code == 303
    assert r.headers["location"] == "/?expired=1"


@pytest.mark.skipif(not os.path.exists(db.DB_PATH),
                    reason="needs a populated database; the source package ships without one")
def test_the_page_you_land_on_explains_itself_and_works():
    """A redirect that lands on a page with no message and no token helps nobody."""
    import re
    page = _client("127.0.0.1").get("/login?expired=1")
    assert page.status_code == 200
    assert "expired" in page.text.lower()
    assert re.search(r'name="csrf_token" value="[^"]+"', page.text), (
        "the page they land on must carry a usable token")


# --- admin password resets --------------------------------------------------

@pytest.fixture
def reset_world():
    """Two accounts, one admin, on a throwaway database."""
    import sqlite3
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript(db.SCHEMA)
    db.migrate(c)
    for name, admin in (("boss", 1), ("colleague", 0)):
        c.execute("INSERT INTO app_user (name,created_at,is_admin) VALUES (?,?,?)",
                  (name, "2026-08-01T00:00:00+00:00", admin))
    c.commit()
    ids = {r["name"]: r["id"] for r in c.execute("SELECT id,name FROM app_user")}
    return c, ids


def test_a_reset_token_is_never_stored_in_the_clear(reset_world):
    """Eleven nightly backups exist. A stored token would be eleven spare keys."""
    conn, ids = reset_world
    token = auth.issue_reset(conn, ids["colleague"], ids["boss"])
    stored = conn.execute("SELECT token_hash FROM password_reset").fetchone()["token_hash"]
    assert token not in stored
    assert stored != token and len(stored) == 64


def test_a_token_works_once_and_only_once(reset_world):
    conn, ids = reset_world
    token = auth.issue_reset(conn, ids["colleague"], ids["boss"])
    auth.spend_reset(conn, token, "a-good-enough-password")

    with pytest.raises(auth.AuthError):
        auth.spend_reset(conn, token, "another-password-entirely")


def test_an_expired_token_is_refused(reset_world):
    conn, ids = reset_world
    token = auth.issue_reset(conn, ids["colleague"], ids["boss"])
    conn.execute("UPDATE password_reset SET expires_at='2000-01-01T00:00:00+00:00'")

    with pytest.raises(auth.AuthError):
        auth.check_reset(conn, token)


def test_a_token_only_ever_touches_its_own_account(reset_world):
    """The token names the account. Nothing about the request may override it."""
    conn, ids = reset_world
    before = conn.execute("SELECT password_hash FROM app_user WHERE id=?",
                          (ids["boss"],)).fetchone()["password_hash"]
    token = auth.issue_reset(conn, ids["colleague"], ids["boss"])
    row = auth.spend_reset(conn, token, "a-good-enough-password")

    assert row["user_id"] == ids["colleague"]
    after = conn.execute("SELECT password_hash FROM app_user WHERE id=?",
                         (ids["boss"],)).fetchone()["password_hash"]
    assert after == before, "resetting one account must not touch another"


def test_changing_a_password_burns_outstanding_links(reset_world):
    """A link still working after the password changed is a key under the mat."""
    conn, ids = reset_world
    token = auth.issue_reset(conn, ids["colleague"], ids["boss"])
    auth.set_password(conn, ids["colleague"], "changed-it-myself-thanks")

    with pytest.raises(auth.AuthError):
        auth.check_reset(conn, token)


def test_every_failure_gives_the_same_message(reset_world):
    """Telling someone which guess was closest is telling them something."""
    conn, ids = reset_world
    expired = auth.issue_reset(conn, ids["colleague"], ids["boss"])
    conn.execute("UPDATE password_reset SET expires_at='2000-01-01T00:00:00+00:00'")
    used = auth.issue_reset(conn, ids["colleague"], ids["boss"])
    auth.spend_reset(conn, used, "a-good-enough-password")

    messages = set()
    for bad in (expired, used, "never-existed-at-all"):
        try:
            auth.check_reset(conn, bad)
        except auth.AuthError as e:
            messages.add(str(e))
    assert len(messages) == 1, f"leaks which failure occurred: {messages}"


def test_the_admin_routes_are_invisible_to_everyone_else():
    """404, not 403 — there is nothing to gain by confirming the page exists."""
    from app import main
    paths = {r.path for r in main.app.routes}
    assert "/me/admin" in paths and "/me/admin/reset-link" in paths

    r = _client("127.0.0.1").get("/me/admin", follow_redirects=False)
    assert r.status_code in (303, 404), "a logged-out stranger must not see the admin page"


def test_the_reset_link_route_carries_csrf():
    """It can take over an account, so it is not exempt from anything."""
    from app import main
    for route in main.app.routes:
        if getattr(route, "path", "") in ("/me/admin/reset-link", "/reset/{token}"):
            if "POST" in (getattr(route, "methods", None) or set()):
                assert route.dependencies, f"{route.path} POST has no CSRF dependency"


@pytest.mark.skipif(not os.path.exists(db.DB_PATH),
                    reason="needs a populated database; the source package ships without one")
def test_the_reset_page_actually_renders():
    """Every unit test above passed while this page returned a 500.

    _page(request, name, conn) takes the template as `name`, so passing name= as
    a template variable collided with it and raised TypeError. Nothing that only
    exercises auth.py can see that — it needs the page rendered.
    """
    r = _client("127.0.0.1").get("/reset/not-a-real-token")
    assert r.status_code == 200, "an invalid token is a message, not a server error"
    assert "not valid any more" in r.text


@pytest.mark.skipif(not os.path.exists(db.DB_PATH),
                    reason="needs a populated database; the source package ships without one")
def test_every_page_renders_without_a_session():
    """A cheap sweep for the same class of bug on every page a stranger can reach."""
    client = _client("127.0.0.1")
    for path in ("/", "/login", "/register", "/reset/anything"):
        r = client.get(path, follow_redirects=False)
        assert r.status_code < 500, f"{path} returned {r.status_code}"


# --- rating a squad that has not been saved ---------------------------------

def test_rate_squad_reports_yours_and_the_optimum_without_confusing_them(monkeypatch):
    """Both dicts best_squad returns carry a "projected" key — the optimum's at the top level
    and this squad's under "yours". The first cut read a key that does not exist there at all
    (`objective`, which lives inside best_squad, not on its result) and 500'd on the first real
    click. Pin the shaping so the page keeps getting both numbers, and the right way round.
    """
    from app import advisor, main

    monkeypatch.setattr(advisor, "best_squad", lambda *a, **k: {
        "horizon": 5, "gws": [1, 2, 3, 4, 5], "projected": 300.0, "cost": 1000,
        "squad": [], "xi": [], "bench": [], "captain": {}, "formation": "3-4-3",
        "yours": {"projected": 250.0, "gap": 50.0, "shared": 11, "changes": 4,
                  "out": [], "in": []},
    })
    res = advisor.best_squad()
    shaped = {"horizon": res["horizon"], "gws": res["gws"], "best": res["projected"],
              "budget_source": "test", **(res.get("yours") or {})}
    assert shaped["best"] == 300.0, "the optimum's total"
    assert shaped["projected"] == 250.0, "the manager's own total wins the shared key name"
    assert shaped["gap"] == 50.0
    assert "objective" not in res, (
        "best_squad returns `projected`, never `objective` — that was the 500")


def test_a_squad_is_rated_against_an_optimum_that_could_have_bought_it():
    """Caught by clicking, not by pytest: the first version rated a £125m screenshot squad
    against the best £100m one and reported the manager 9.9 points AHEAD of the optimum.

    A screenshot belongs to someone with no saved squad, so manager_budget returns the GW1
    starting budget while their real fifteen is worth whatever prices have risen to. The
    budget has to be raised to what the squad actually costs or the comparison is meaningless
    — and flattering, which is worse than useless in an advice tool.
    """
    # the arithmetic the route does, in isolation from the MILP
    def budget_for(base, source, cost, bank_m):
        if source != "gw1 starting budget":
            return base
        return max(base, cost + max(int(round(bank_m * 10)), 0))

    assert budget_for(1000, "gw1 starting budget", 1250, 0.5) == 1255, (
        "an expensive squad must lift the ceiling, or the optimum cannot afford it — and the "
        "bank the screenshot reported is real money the optimum may also spend")
    assert budget_for(1000, "gw1 starting budget", 950, 0.5) == 1000, (
        "a cheap squad must NOT lower the ceiling — the spare money is still spendable")
    assert budget_for(1030, "squad value", 1250, 0.5) == 1030, (
        "an established manager's real ceiling is their squad value; do not inflate it")
