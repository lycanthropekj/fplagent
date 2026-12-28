"""Professor xG — FastAPI app, self-service accounts, LAN-only.

Anyone on the office network can register and manage their own squad.

One structural decision does most of the security work: **no route accepts a
user id from the URL.** Every page operates on whoever is in the session, so
there is no `/u/7` to edit into `/u/8`. Access control that depends on
remembering to check an id is access control that eventually gets forgotten.

Still not internet-facing. There is no email verification and no TLS — a
colleague on the office LAN can see traffic. Fine for a mini-league, not fine
anywhere else. Password recovery is an admin issuing a one-time link, because
with no email there is nothing to send a self-service reset to.
"""
from __future__ import annotations

import json
import os
import random
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool
from starlette.middleware.sessions import SessionMiddleware

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import advisor, auth, db, ingest, live, manager_sync, pricing, squad_rules
from app.squad_rules import SQUAD_SIZE
from app import optimizer as opt
from app import projections as pj

BASE = os.path.dirname(os.path.abspath(__file__))


@asynccontextmanager
async def lifespan(_app):
    # Bring the schema up to date before serving anything. Only the sync scripts
    # used to do this, so a deploy that added a column served errors until the
    # next nightly run — the app booting happily against a schema it cannot query
    # is exactly the failure db.MIGRATIONS exists to prevent. Idempotent.
    for change in db.migrate_all():
        print(f"migrated: {change}")
    # Prices move daily and injury news lands at any hour, so a background
    # refresh keeps the app current instead of showing yesterday's figures.
    live.start(on_change=lambda res: get_ctx(force=True))
    yield


app = FastAPI(title="Professor xG", lifespan=lifespan)
app.add_middleware(SessionMiddleware, secret_key=auth.get_secret(),
                   session_cookie="profxg", max_age=60 * 60 * 24 * 30,
                   same_site="lax",
                   # 1 on the VPS (served over HTTPS behind Caddy); the office LAN copy stays plain HTTP.
                   https_only=os.environ.get("SECURE_COOKIES", "0") == "1")
templates = Jinja2Templates(directory=os.path.join(BASE, "templates"))

MAX_UPLOAD = 8 * 1024 * 1024
# Rate a squad over the horizon its decisions are made on. Backtesting put this model ahead
# of form over six gameweeks (0.349 v 0.236) and BEHIND it week-to-week (0.679 v 0.735), so a
# one-week rating would score it where it is known to be weakest.
RATE_HORIZON = 5

# Money deliberately left unspent. Spending to the last penny leaves no room for
# a price rise or a quick swap, and a squad that costs exactly the budget is a
# sign of a model taking itself too seriously.
RESERVE_RANGE = (3, 15)      # tenths: £0.3m - £1.5m
DEFAULT_RESERVE = 5

_ctx: pj.Context | None = None


def get_ctx(force: bool = False) -> pj.Context:
    global _ctx
    if _ctx is None or force:
        with db.session() as conn:
            _ctx = pj.build_context(conn)
    return _ctx


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RedirectToLogin(HTTPException):
    def __init__(self, to: str = "/login"):
        super().__init__(status_code=303, headers={"Location": to})


def current_user(request: Request, conn) -> dict | None:
    uid = request.session.get("uid")
    if not uid:
        return None
    row = conn.execute("SELECT * FROM app_user WHERE id=?", (uid,)).fetchone()
    if not row:
        request.session.clear()      # account deleted out from under the cookie
        return None
    return dict(row)


def require_user(request: Request, conn) -> dict:
    u = current_user(request, conn)
    if not u:
        raise RedirectToLogin()
    return u


def require_admin(request: Request, conn) -> dict:
    """An admin, or a flat 404.

    404 rather than 403 on purpose: these routes can take over an account, and
    there is nothing to gain by confirming to a logged-in colleague that an
    admin area exists and they are simply not in it.
    """
    u = require_user(request, conn)
    if not u.get("is_admin"):
        raise HTTPException(status_code=404, detail="Not Found")
    return u


def season_started(conn) -> bool:
    """Has a gameweek actually been played yet?

    Matters for labelling: before the opener, FPL's `total_points` still carries
    *last* season's figures. Calling that column "Season" would be a lie, and a
    useful signal presented as the wrong thing is worse than no signal.
    """
    r = conn.execute("SELECT COUNT(*) c FROM gameweek WHERE finished=1").fetchone()
    return bool(r and r["c"])


def current_gw(conn) -> int:
    r = conn.execute("SELECT id FROM gameweek WHERE is_next=1 ORDER BY id LIMIT 1").fetchone()
    if r:
        return r["id"]
    r = conn.execute("SELECT MIN(id) AS id FROM gameweek WHERE finished=0").fetchone()
    return (r["id"] if r and r["id"] else 1)


def parse_player_ids(raw) -> list[int]:
    """Ids out of a request body, tolerating what a client can actually send.

    The screenshot page posts the player chosen for each row, and a row that matched nothing
    carries null. `int(None)` is a 500; a squad of the wrong size is a 400 that says so, which
    is what validate_squad already produces.
    """
    out = []
    for x in raw or []:
        try:
            v = int(x)
        except (TypeError, ValueError):
            continue
        if v:
            out.append(v)
    return out


def armband(body: dict, key: str, ids: list[int]) -> int | None:
    """A captain/vice id from the body, but only if that player is in the squad being saved.

    The screenshot knows the armband; the builder has no control for it. Either way an id
    naming somebody who is not in the fifteen is meaningless, and storing it would leave a
    squad whose captain it does not contain.
    """
    try:
        v = int(body.get(key) or 0)
    except (TypeError, ValueError):
        return None
    return v if v in ids else None


def load_squad(conn, user_id: int, gw: int) -> dict | None:
    s = conn.execute("SELECT * FROM squad WHERE user_id=? AND gw=?", (user_id, gw)).fetchone()
    if not s:
        s = conn.execute(
            "SELECT * FROM squad WHERE user_id=? ORDER BY gw DESC LIMIT 1", (user_id,)).fetchone()
    if not s:
        return None
    picks = conn.execute(
        "SELECT player_id, slot FROM squad_pick WHERE squad_id=? ORDER BY slot", (s["id"],)
    ).fetchall()
    return {"row": dict(s), "player_ids": [p["player_id"] for p in picks]}


def purchase_prices(conn, user_id: int) -> dict[int, int]:
    """What this manager paid for each player they already hold.

    FPL only exposes purchase price through the authenticated `/my-team/`
    endpoint, which would mean asking for someone's FPL password. Instead the
    price is recorded the first time a player shows up in their squad and
    carried forward, so it stays right through every later gameweek.
    """
    rows = conn.execute(
        """SELECT sp.player_id, sp.purchase_cost
             FROM squad_pick sp JOIN squad s ON s.id = sp.squad_id
            WHERE s.user_id = ? AND sp.purchase_cost IS NOT NULL
            ORDER BY s.gw DESC""", (user_id,)).fetchall()
    out: dict[int, int] = {}
    for r in rows:                      # newest gameweek first, so keep the first seen
        out.setdefault(r["player_id"], r["purchase_cost"])
    return out


def save_squad(conn, user_id: int, gw: int, player_ids: list[int], *, source: str,
               bank: int = 0, free_transfers: int = 1,
               captain_id: int | None = None, vice_id: int | None = None) -> int:
    held = purchase_prices(conn, user_id)
    now = {r["id"]: r["now_cost"] for r in conn.execute(
        "SELECT id, now_cost FROM player")}

    conn.execute("DELETE FROM squad WHERE user_id=? AND gw=?", (user_id, gw))
    sid = conn.execute(
        """INSERT INTO squad (user_id,gw,source,bank,free_transfers,captain_id,vice_id,created_at)
           VALUES (?,?,?,?,?,?,?,?)""",
        (user_id, gw, source, bank, free_transfers, captain_id, vice_id, _now())).lastrowid
    conn.executemany(
        "INSERT INTO squad_pick (squad_id,player_id,slot,purchase_cost) VALUES (?,?,?,?)",
        [(sid, pid, i + 1, held.get(pid, now.get(pid)))
         for i, pid in enumerate(player_ids)])
    return sid


def owned_sell_values(conn, user_id: int, gw: int) -> dict[int, int]:
    """What each player in this manager's squad would fetch if sold.

    Anyone here is already owned, so including them costs the sale forgone
    rather than today's price — which is why a price rise does not turn a legal
    squad into an illegal one.
    """
    sq = load_squad(conn, user_id, gw)
    if not sq:
        return {}
    rows = conn.execute(
        """SELECT sp.player_id, sp.purchase_cost, p.now_cost
             FROM squad_pick sp JOIN player p ON p.id = sp.player_id
            WHERE sp.squad_id = ?""", (sq["row"]["id"],)).fetchall()
    return {r["player_id"]: pricing.sell_value(
        r["purchase_cost"] or r["now_cost"], r["now_cost"]) for r in rows}


def manager_budget(conn, user_id: int, gw: int) -> tuple[int, str]:
    """This manager's spending ceiling, and where the figure came from.

    Everyone starts on £100.0m and then diverges: prices move, and selling only
    returns half of any gain, so by GW10 no two managers have the same budget.
    """
    sq = load_squad(conn, user_id, gw)
    if not sq:
        return squad_rules.BUDGET, "gw1 starting budget"

    rows = conn.execute(
        """SELECT sp.player_id, sp.purchase_cost, p.now_cost
             FROM squad_pick sp JOIN player p ON p.id = sp.player_id
            WHERE sp.squad_id = ?""", (sq["row"]["id"],)).fetchall()
    picks = [(r["purchase_cost"], r["now_cost"]) for r in rows]
    bank = sq["row"]["bank"] or 0

    # FPL's own figures win when we have them — they account for a squad that
    # existed before this app ever saw it.
    latest = conn.execute(
        """SELECT team_value, bank FROM manager_gw
            WHERE user_id=? AND team_value IS NOT NULL
            ORDER BY gw DESC LIMIT 1""", (user_id,)).fetchone()
    fpl_value = latest["team_value"] if latest else None
    fpl_bank = latest["bank"] if latest else None
    return pricing.effective_budget(picks, bank, fpl_value, fpl_bank, gw=gw,
                                    starting_budget=squad_rules.BUDGET)


def others_squads(conn, user_id: int, gw: int) -> list[list[int]]:
    """Squads belonging to everyone except this manager, for this gameweek.

    Both what others have saved and what they have already been offered — a
    suggestion counts, because two people can be suggested a squad before
    either of them saves it.
    """
    out: list[list[int]] = []
    rows = conn.execute(
        """SELECT s.id, GROUP_CONCAT(sp.player_id) AS ids
             FROM squad s JOIN squad_pick sp ON sp.squad_id = s.id
            WHERE s.user_id != ? AND s.gw = ?
            GROUP BY s.id""", (user_id, gw)).fetchall()
    for r in rows:
        out.append([int(x) for x in (r["ids"] or "").split(",") if x])
    for r in conn.execute(
            "SELECT player_ids FROM suggested_squad WHERE user_id != ? AND gw = ?",
            (user_id, gw)):
        try:
            out.append([int(x) for x in json.loads(r["player_ids"])])
        except (ValueError, TypeError):
            continue
    return [sq for sq in out if len(sq) == 15]


def save_suggestion(conn, user_id: int, gw: int, squad: list[int]) -> None:
    conn.execute(
        """INSERT INTO suggested_squad (user_id, gw, player_ids, created_at)
           VALUES (?,?,?,?)
           ON CONFLICT(user_id, gw) DO UPDATE SET
             player_ids=excluded.player_ids, created_at=excluded.created_at""",
        (user_id, gw, json.dumps(sorted(squad)), _now()))


def _page(request, name, conn, **kw):
    gw = kw.pop("gw", None) or current_gw(conn)
    dl = conn.execute("SELECT deadline_time FROM gameweek WHERE id=?", (gw,)).fetchone()
    return templates.TemplateResponse(request, name, {
        "request": request, "gw": gw,
        # Every page goes through here, so every form and every script has a
        # token available without each route remembering to pass one.
        "csrf_token": auth.csrf_token(request.session),
        # Set when we bounced someone off an expired form. Read here rather than
        # in each route, so a page that grows a form later gets it for free.
        "expired": request.query_params.get("expired") == "1",
        "reset_done": request.query_params.get("reset") == "1",
        "deadline": dl["deadline_time"] if dl else None, **kw})


async def require_csrf(request: Request) -> None:
    """Reject a state-changing request that did not come from one of our pages.

    Accepts the token from a form field or the `X-CSRF-Token` header, because
    this application posts both ways: the account forms are ordinary HTML, the
    squad builder uses fetch.

    Not every route here needs it equally. A cross-site page can post a form or
    a multipart upload without a preflight, so those are genuinely exposed; the
    JSON endpoints are currently unreachable cross-site because their content
    type forces a preflight and no CORS is configured. That is protection by
    accident — one permissive CORS line would remove it — so they carry the
    token too.
    """
    token = request.headers.get("X-CSRF-Token")
    if not token:
        ctype = request.headers.get("content-type", "")
        if ctype.startswith(("application/x-www-form-urlencoded", "multipart/form-data")):
            form = await request.form()
            token = form.get("csrf_token")
    if not auth.csrf_ok(request.session, token):
        raise CsrfError()


class CsrfError(HTTPException):
    """A rejected request, handled differently depending on who is looking.

    The squad builder posts JSON and renders whatever comes back, so a JSON 403
    is the right answer there. A person submitting a login form is not reading
    JSON — and that is not hypothetical. A page left open across a deploy carries
    no token, and the first real attempt to log in after this check shipped got
    `{"detail":"bad or missing CSRF token"}` on a blank white page, with nothing
    to click and no hint that a reload would fix it. They gave up.
    """

    def __init__(self):
        super().__init__(status_code=403, detail="bad or missing CSRF token")


# Where to send someone whose form expired. A fixed map, never a target taken
# from the request — a redirect built from user input is an open redirect, and a
# route missing from this map simply gets the JSON 403 instead.
CSRF_RETURN_TO = {
    "/login": "/login",
    "/register": "/register",
    "/logout": "/",
    "/me/settings/manager": "/me/settings",
    "/me/settings/password": "/me/settings",
    "/me/upload": "/me/upload",
    "/me/squad": "/me/build",
    "/me/admin/reset-link": "/me/admin",
}


def _csrf_return_to(path: str) -> str | None:
    """Where to send a browser whose form expired, or None to answer in JSON.

    `/reset/<token>` carries its own token in the path, so it cannot live in the
    map — but it is the one page where being bounced to a generic error would
    strand someone mid-recovery. It returns to itself; the token is validated
    again on the way in, so nothing is trusted by virtue of being in a URL.
    """
    if path.startswith("/reset/") and path.count("/") == 2:
        return path
    return CSRF_RETURN_TO.get(path)


@app.exception_handler(CsrfError)
async def csrf_failed(request: Request, exc: CsrfError):
    """Hand a browser back a working page; hand a script back JSON."""
    target = _csrf_return_to(request.url.path)
    wants_html = "text/html" in request.headers.get("accept", "")
    if not target or not wants_html:
        return JSONResponse({"detail": exc.detail}, status_code=403)

    if request.url.path == "/logout":
        # A logout that fails should still log you out. Refusing to end a session
        # because a token went stale strands someone on an error page instead of
        # doing the safe, obvious thing.
        request.session.clear()
    else:
        # Mint a fresh one now, so the page they land on works immediately.
        auth.csrf_token(request.session)
    return RedirectResponse(f"{target}?expired=1", status_code=303)


# --- accounts ---------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    with db.session() as conn:
        if current_user(request, conn):
            return RedirectResponse("/me", status_code=303)
        n = conn.execute("SELECT COUNT(*) c FROM app_user").fetchone()["c"]
        return _page(request, "landing.html", conn, n_users=n)


@app.get("/register", response_class=HTMLResponse)
def register_page(request: Request):
    with db.session() as conn:
        return _page(request, "register.html", conn, error=None, values={})


@app.post("/register", dependencies=[Depends(require_csrf)])
def register_submit(request: Request, username: str = Form(...), password: str = Form(...),
                    password2: str = Form(""), manager_id: str = Form("")):
    values = {"username": username, "manager_id": manager_id}
    with db.session() as conn:
        if password != password2:
            return _page(request, "register.html", conn,
                         error="The two passwords do not match.", values=values)

        mid, confirmed = None, None
        if manager_id.strip():
            try:
                info = manager_sync.validate(manager_id.strip())
                mid, confirmed = info["manager_id"], info
            except manager_sync.ManagerError as e:
                return _page(request, "register.html", conn, error=str(e), values=values)

        try:
            uid = auth.register(conn, username, password, manager_id=mid)
        except auth.AuthError as e:
            return _page(request, "register.html", conn, error=str(e), values=values)

        if confirmed:
            conn.execute(
                "UPDATE app_user SET manager_name=?, manager_team_name=? WHERE id=?",
                (confirmed["name"], confirmed["team_name"], uid))
            try:
                manager_sync.sync_user(conn, uid, save_squad=save_squad)
            except manager_sync.ManagerError:
                pass   # pre-season, or FPL unreachable — the account is still fine
        request.session["uid"] = uid
    return RedirectResponse("/me", status_code=303)


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    with db.session() as conn:
        if current_user(request, conn):
            return RedirectResponse("/me", status_code=303)
        return _page(request, "login.html", conn, error=None)


@app.post("/login", dependencies=[Depends(require_csrf)])
def login_submit(request: Request, username: str = Form(...), password: str = Form(...)):
    with db.session() as conn:
        try:
            row = auth.authenticate(conn, username, password)
        except auth.AuthError as e:
            return _page(request, "login.html", conn, error=str(e))
        request.session.clear()          # new session id on privilege change
        request.session["uid"] = row["id"]
    return RedirectResponse("/me", status_code=303)


@app.post("/logout", dependencies=[Depends(require_csrf)])
def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/", status_code=303)


# --- the app ----------------------------------------------------------------

@app.get("/me", response_class=HTMLResponse)
def dashboard(request: Request):
    with db.session() as conn:
        user = require_user(request, conn)
        gw = current_gw(conn)
        sq = load_squad(conn, user["id"], gw)
        rec = None
        budget, budget_source = manager_budget(conn, user["id"], gw)
        if sq:
            chips = {r["chip"] for r in conn.execute(
                "SELECT chip FROM chip_used WHERE user_id=?", (user["id"],))}
            # What each held player actually frees up if sold — purchase price
            # plus half the gain, not the listed price.
            sv_rows = conn.execute(
                """SELECT sp.player_id, sp.purchase_cost, p.now_cost
                     FROM squad_pick sp JOIN player p ON p.id = sp.player_id
                    WHERE sp.squad_id = ?""", (sq["row"]["id"],)).fetchall()
            sell_values = {
                r["player_id"]: pricing.sell_value(
                    r["purchase_cost"] or r["now_cost"], r["now_cost"])
                for r in sv_rows}
            rec = advisor.recommend(
                conn, sq["player_ids"], gw, bank=sq["row"]["bank"],
                free_transfers=sq["row"]["free_transfers"], chips_used=chips,
                ctx=get_ctx(), sell_values=sell_values)
        season = [dict(r) for r in conn.execute(
            "SELECT * FROM manager_gw WHERE user_id=? ORDER BY gw", (user["id"],))]
        return _page(request, "dashboard.html", conn, user=user, rec=rec,
                     has_squad=sq is not None, season=season,
                     season_label=("Season" if season_started(conn) else "Last season"),
                     season_started=season_started(conn),
                     budget=budget, budget_source=budget_source,
                     bank=sq["row"]["bank"] if sq else 0,
                     squad_source=sq["row"]["source"] if sq else None)


@app.get("/me/recommendations", response_class=HTMLResponse)
def recommendations(request: Request):
    """What the model would do, as opposed to what the manager has done.

    Deliberately separate from Squad Home: that page is about the team you own,
    this one about the team you could have.
    """
    with db.session() as conn:
        user = require_user(request, conn)
        gw = current_gw(conn)
        sq = load_squad(conn, user["id"], gw)
        budget, budget_source = manager_budget(conn, user["id"], gw)
        sells = owned_sell_values(conn, user["id"], gw)
        mine = sq["player_ids"] if sq else None
        ctx = get_ctx()

        this_gw = advisor.best_squad(conn, gw, ctx=ctx, horizon=1, budget=budget,
                                     compare_to=mine, sell_values=sells)
        next_five = advisor.best_squad(conn, gw, ctx=ctx, horizon=5, budget=budget,
                                       compare_to=mine, sell_values=sells)
        watch = advisor.squad_watch(conn, mine, gw, ctx=ctx, budget=budget,
                                    sell_values=sells) if mine else []

        # Where the one-week and five-week answers disagree is where the
        # interesting decisions are.
        a, b = {p["id"] for p in this_gw["squad"]}, {p["id"] for p in next_five["squad"]}
        only_now = [p for p in this_gw["squad"] if p["id"] not in b]
        only_later = [p for p in next_five["squad"] if p["id"] not in a]

        return _page(request, "recommendations.html", conn, user=user,
                     this_gw=this_gw, next_five=next_five, watch=watch,
                     has_squad=bool(mine), budget=budget,
                     budget_source=budget_source,
                     only_now=only_now, only_later=only_later,
                     season_label=("Season" if season_started(conn) else "Last season"))


@app.get("/me/build", response_class=HTMLResponse)
def build_page(request: Request):
    with db.session() as conn:
        user = require_user(request, conn)
        gw = current_gw(conn)
        sq = load_squad(conn, user["id"], gw)
        budget, budget_source = manager_budget(conn, user["id"], gw)
        return _page(request, "build.html", conn, user=user,
                     existing=sq["player_ids"] if sq else [],
                     bank=sq["row"]["bank"] if sq else 0,
                     budget=budget, budget_source=budget_source,
                     free_transfers=sq["row"]["free_transfers"] if sq else 1)


@app.post("/me/squad", dependencies=[Depends(require_csrf)])
async def post_squad(request: Request):
    body = await request.json()
    with db.session() as conn:
        user = require_user(request, conn)
        gw = current_gw(conn)
        ids = parse_player_ids(body.get("player_ids"))
        declared = int(round(float(body.get("bank", 0)) * 10))
        budget, source = manager_budget(conn, user["id"], gw)
        fresh = (source == "gw1 starting budget")
        if fresh:
            # Someone describing a team they already own can tell us their bank,
            # which raises what they can afford.
            budget += declared

        errs = ingest.validate_squad(conn, ids, budget=budget)
        if errs:
            return JSONResponse({"ok": False, "errors": errs}, status_code=400)

        # Money has to be conserved. A squad that costs less than the budget
        # leaves the difference in the bank — storing the form's value instead
        # silently destroyed whatever a suggestion deliberately held back.
        cost = 0
        if ids:
            qs = ",".join("?" * len(ids))
            cost = conn.execute(
                f"SELECT COALESCE(SUM(now_cost),0) FROM player WHERE id IN ({qs})",
                ids).fetchone()[0]
        bank = max(0, budget - cost)

        # captain/vice are optional: the builder has no armband control, the screenshot and
        # manager_id routes both know them, and save_squad has always accepted them.
        save_squad(conn, user["id"], gw, ids,
                   source=body.get("source", "form"), bank=bank,
                   free_transfers=int(body.get("free_transfers", 1)),
                   captain_id=armband(body, "captain_id", ids),
                   vice_id=armband(body, "vice_id", ids))
        return {"ok": True, "redirect": "/me", "bank": bank, "cost": cost}


@app.get("/me/upload", response_class=HTMLResponse)
def upload_page(request: Request):
    with db.session() as conn:
        user = require_user(request, conn)
        # Reading a screenshot needs a key the service may not have been given.
        # Saying so on the page beats letting someone find a screenshot, crop it,
        # upload it and only then be told — which is what used to happen.
        return _page(request, "upload.html", conn, user=user,
                     vision_ready=bool(os.environ.get("OPENAI_API_KEY")))


@app.post("/me/upload", dependencies=[Depends(require_csrf)])
async def post_upload(request: Request, file: UploadFile = File(...)):
    with db.session() as conn:
        require_user(request, conn)
    data = await file.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "image too large (max 8MB)")
    if not data:
        raise HTTPException(400, "empty upload")
    try:
        # A network round trip to a vision model, seconds long. On the event
        # loop it would stop every other request in the process for its whole
        # duration; in the threadpool it only costs the person uploading.
        extraction = await run_in_threadpool(ingest.parse_screenshot, data)
    except Exception as e:
        raise HTTPException(502, f"could not read the screenshot: {e}")
    with db.session() as conn:
        return ingest.resolve_screenshot(conn, extraction)


@app.get("/me/settings", response_class=HTMLResponse)
def settings_page(request: Request):
    with db.session() as conn:
        user = require_user(request, conn)
        return _page(request, "settings.html", conn, user=user, error=None, ok=None)


@app.post("/me/settings/manager", dependencies=[Depends(require_csrf)])
def settings_manager(request: Request, manager_id: str = Form("")):
    with db.session() as conn:
        user = require_user(request, conn)
        raw = manager_id.strip()
        if not raw:
            conn.execute("""UPDATE app_user SET manager_id=NULL, manager_name=NULL,
                            manager_team_name=NULL WHERE id=?""", (user["id"],))
            return _page(request, "settings.html", conn, user=dict(user, manager_id=None),
                         error=None, ok="Manager id removed.")
        try:
            info = manager_sync.validate(raw)
        except manager_sync.ManagerError as e:
            return _page(request, "settings.html", conn, user=user, error=str(e), ok=None)

        conn.execute("""UPDATE app_user SET manager_id=?, manager_name=?, manager_team_name=?
                        WHERE id=?""",
                     (info["manager_id"], info["name"], info["team_name"], user["id"]))
        try:
            res = manager_sync.sync_user(conn, user["id"], save_squad=save_squad)
            note = res.get("squad", "")
        except manager_sync.ManagerError as e:
            note = str(e)
        user = conn.execute("SELECT * FROM app_user WHERE id=?", (user["id"],)).fetchone()
        return _page(request, "settings.html", conn, user=dict(user), error=None,
                     ok=f"Linked to “{info['team_name']}”. {note}")


@app.post("/me/settings/password", dependencies=[Depends(require_csrf)])
def settings_password(request: Request, current: str = Form(...),
                      new_password: str = Form(...), new_password2: str = Form("")):
    with db.session() as conn:
        user = require_user(request, conn)
        if new_password != new_password2:
            return _page(request, "settings.html", conn, user=user,
                         error="The two new passwords do not match.", ok=None)
        try:
            auth.authenticate(conn, user["name"], current)
            auth.set_password(conn, user["id"], new_password)
        except auth.AuthError as e:
            return _page(request, "settings.html", conn, user=user, error=str(e), ok=None)
        return _page(request, "settings.html", conn, user=user, error=None,
                     ok="Password changed.")


# --- admin: password resets -------------------------------------------------

@app.get("/me/admin", response_class=HTMLResponse)
def admin_page(request: Request):
    with db.session() as conn:
        user = require_admin(request, conn)
        users = [dict(r) for r in conn.execute(
            # Never select password_hash. A page that cannot render a hash cannot
            # leak one by accident later.
            """SELECT id, name, manager_id, manager_team_name, created_at, is_admin
                 FROM app_user ORDER BY id""")]
        return _page(request, "admin.html", conn, user=user, users=users,
                     link=None, link_for=None, error=None,
                     ttl=auth.RESET_TTL_MINUTES)


@app.post("/me/admin/reset-link", dependencies=[Depends(require_csrf)])
def admin_reset_link(request: Request, user_id: int = Form(...)):
    """Issue a one-time reset link for someone who is locked out.

    The admin never sets the password and never learns it — they hand over a
    link, the person sets their own. An admin who types passwords for people
    ends up knowing them and sending them over chat, which is worse than the
    problem being solved.
    """
    with db.session() as conn:
        admin = require_admin(request, conn)
        target = conn.execute("SELECT id, name FROM app_user WHERE id=?",
                              (user_id,)).fetchone()
        users = [dict(r) for r in conn.execute(
            """SELECT id, name, manager_id, manager_team_name, created_at, is_admin
                 FROM app_user ORDER BY id""")]
        if not target:
            return _page(request, "admin.html", conn, user=admin, users=users,
                         link=None, link_for=None, error="No such account.",
                         ttl=auth.RESET_TTL_MINUTES)

        token = auth.issue_reset(conn, target["id"], admin["id"])
        # A route that can take over an account and leaves no trace has no place
        # on a shared network. The token is not logged — only that it happened.
        print(f"[admin] {admin['name']} issued a reset link for {target['name']} "
              f"({auth.RESET_TTL_MINUTES}m)", flush=True)
        return _page(request, "admin.html", conn, user=admin, users=users,
                     link=str(request.base_url).rstrip("/") + f"/reset/{token}",
                     link_for=target["name"], error=None,
                     ttl=auth.RESET_TTL_MINUTES)


@app.get("/reset/{token}", response_class=HTMLResponse)
def reset_page(request: Request, token: str):
    with db.session() as conn:
        try:
            row = auth.check_reset(conn, token)
        except auth.AuthError as e:
            return _page(request, "reset.html", conn, account=None, token=token,
                         error=str(e), ok=None)
        return _page(request, "reset.html", conn, account=row["name"], token=token,
                     error=None, ok=None)


@app.post("/reset/{token}", dependencies=[Depends(require_csrf)])
def reset_submit(request: Request, token: str, new_password: str = Form(...),
                 new_password2: str = Form("")):
    with db.session() as conn:
        try:
            row = auth.check_reset(conn, token)
        except auth.AuthError as e:
            return _page(request, "reset.html", conn, account=None, token=token,
                         error=str(e), ok=None)
        if new_password != new_password2:
            return _page(request, "reset.html", conn, account=row["name"], token=token,
                         error="The two passwords do not match.", ok=None)
        try:
            auth.spend_reset(conn, token, new_password)
        except auth.AuthError as e:
            return _page(request, "reset.html", conn, account=row["name"], token=token,
                         error=str(e), ok=None)
        print(f"[admin] reset link spent for {row['name']}", flush=True)
    return RedirectResponse("/login?reset=1", status_code=303)


@app.post("/me/sync", dependencies=[Depends(require_csrf)])
def sync_me(request: Request):
    """Pull this user's squad and season record from FPL on demand."""
    with db.session() as conn:
        user = require_user(request, conn)
        if not user["manager_id"]:
            return JSONResponse({"ok": False, "error": "No manager id saved."}, status_code=400)
        try:
            res = manager_sync.sync_user(conn, user["id"], save_squad=save_squad)
        except manager_sync.ManagerError as e:
            return JSONResponse({"ok": False, "error": str(e)}, status_code=502)
        return res


# --- data for the builder ---------------------------------------------------

@app.get("/api/players")
def api_players(request: Request):
    with db.session() as conn:
        require_user(request, conn)
        gw = current_gw(conn)
        rows = conn.execute(
            """SELECT p.id,p.web_name,p.position,p.now_cost,p.status,p.news,
                      p.event_points,p.total_points,p.form,
                      t.short_name AS team
                 FROM player p JOIN team t ON t.id=p.team_id""").fetchall()
    proj = pj.project_gw(get_ctx(), gw)
    out = []
    for r in rows:
        pr = proj.get(r["id"], {})
        out.append({"id": r["id"], "name": r["web_name"], "pos": r["position"],
                    "team": r["team"], "cost": r["now_cost"],
                    "xpts": round(pr.get("xpts", 0.0), 2),
                    "p_start": round(pr.get("p_start", 0.0), 2),
                    "last_gw": r["event_points"] or 0,
                    "season": r["total_points"] or 0,
                    "form": round(r["form"] or 0.0, 1),
                    "status": r["status"], "news": r["news"] or ""})
    out.sort(key=lambda x: -x["xpts"])
    with db.session() as conn:
        started = season_started(conn)
    return {"gw": gw, "players": out, "season_started": started,
            "season_label": "Season" if started else "Last season"}


@app.post("/api/rejig", dependencies=[Depends(require_csrf)])
async def api_rejig(request: Request):
    """Reshuffle the squad the manager already has into a different one.

    Not a transfer plan — it ignores transfer costs and asks what else this
    budget could buy, which is what a wildcard week actually looks like. Useful
    when someone likes the idea of their team but wants to see other options.
    """
    body = {}
    try:
        body = await request.json()
    except Exception:
        pass
    changes = max(1, min(int(body.get("changes", 4)), 11))

    with db.session() as conn:
        user = require_user(request, conn)
        gw = current_gw(conn)
        budget, source = manager_budget(conn, user["id"], gw)
        sq = load_squad(conn, user["id"], gw)
        others = others_squads(conn, user["id"], gw)

    current = [int(x) for x in body.get("player_ids", [])] or (
        sq["player_ids"] if sq else [])
    if len(current) != 15:
        return JSONResponse(
            {"ok": False, "error": "Pick or save a full squad of 15 first."},
            status_code=400)

    ctx = get_ctx()
    last = max(ctx.fixtures_by_gw) if ctx.fixtures_by_gw else gw
    gws = list(range(gw, min(gw + 6, last + 1)))
    xpts = {g: pj.project_gw(ctx, g) for g in gws}
    players = {pid: {"position": r.position, "team_id": r.team_id, "now_cost": r.price}
               for pid, r in ctx.rates.items()}

    rng = random.Random()
    reserve = (int(round(float(body["reserve"]) * 10)) if "reserve" in body
               else rng.randint(*RESERVE_RANGE))
    reserve = max(0, min(reserve, 200))
    spendable = max(400, budget - reserve)

    avoid = [current] + others

    def solve():
        """The blocking half: ~0.6s of solver, off the event loop."""
        before = opt.evaluate_squad(players, xpts, gws,
                                    [p for p in current if p in players])
        for drop in range(len(avoid)):
            try:
                return before, opt.build_squad(
                    players, xpts, gws, budget=spendable,
                    different_from=avoid[drop:], min_difference=changes,
                    min_spend=spendable - 30, seed=rng.random(),
                    jitter=0.05 if gw <= 1 else 0.015)
            except opt.Infeasible:
                continue
        return before, None

    before, res = await run_in_threadpool(solve)
    if res is None:
        return JSONResponse(
            {"ok": False, "error": f"Could not find a squad {changes} changes away. "
                                   "Try asking for fewer changes."}, status_code=400)

    with db.session() as conn:
        save_suggestion(conn, user["id"], gw, res["squad"])
    gone = sorted(set(current) - set(res["squad"]))
    came = sorted(set(res["squad"]) - set(current))
    return {"ok": True, "squad": res["squad"], "cost": res["cost"],
            "budget": budget, "in_bank": budget - res["cost"],
            "changed": len(came), "out": gone, "in": came,
            "projected": round(res["objective"] or 0, 1),
            "was": round(before, 1),
            "delta": round((res["objective"] or 0) - before, 1)}


@app.post("/api/squad-check", dependencies=[Depends(require_csrf)])
async def api_squad_check(request: Request):
    """Live constraint state for a partly-built squad.

    The builder asks the server rather than working this out in the browser, so
    there is exactly one implementation of the rules and the tests cover it.
    """
    body = await request.json()
    with db.session() as conn:
        user = require_user(request, conn)
        rows = conn.execute(
            """SELECT p.id, p.position, p.now_cost, t.short_name AS team
                 FROM player p JOIN team t ON t.id=p.team_id""").fetchall()
        gw = current_gw(conn)
        budget, source = manager_budget(conn, user["id"], gw)
        sells = owned_sell_values(conn, user["id"], gw)
        # A bank typed into the builder only applies before any squad exists;
        # afterwards the ceiling comes from what the squad is actually worth.
        if source == "gw1 starting budget":
            budget += int(round(float(body.get("bank", 0)) * 10))
    players = squad_rules.from_rows(rows, sell_values=sells)
    picked = {int(x) for x in body.get("player_ids", []) if int(x) in players}
    return squad_rules.check(players, picked, budget=budget, budget_source=source)


@app.post("/api/rate-squad", dependencies=[Depends(require_csrf)])
async def api_rate_squad(request: Request):
    """How good is this fifteen — WITHOUT saving it.

    Reads a squad off a screenshot and wants a verdict before committing to it, so this
    takes the ids in the body rather than loading the manager's stored squad. All the work
    already exists: best_squad's `compare_to` branch returns the projection of your fifteen,
    the gap to the optimum, and which players account for it.

    Rated over FIVE gameweeks, not one. The model was measured on the window its decisions
    actually use — it beats form over six gameweeks and loses to it week-to-week — so a
    one-week verdict would judge a squad exactly where this model is weakest, and a squad is
    a multi-week commitment anyway.
    """
    body = await request.json()
    with db.session() as conn:
        user = require_user(request, conn)
        gw = current_gw(conn)
        budget, budget_source = manager_budget(conn, user["id"], gw)
        sells = owned_sell_values(conn, user["id"], gw)
        ids = parse_player_ids(body.get("player_ids"))
        rows = conn.execute(
            f"SELECT id, now_cost FROM player WHERE id IN ({','.join('?' * len(ids))})",
            ids).fetchall() if ids else []
        cost_of = {r["id"]: r["now_cost"] for r in rows}
    unknown = [i for i in ids if i not in cost_of]
    if len(ids) != SQUAD_SIZE or unknown:
        return JSONResponse(
            {"error": f"need {SQUAD_SIZE} known players to rate a squad"}, status_code=400)

    # ⚠ Rate this squad against an optimum that could actually have BOUGHT it.
    # A screenshot squad belongs to someone who has no saved squad here, so manager_budget
    # returns the £100.0m starting budget — while a real mid-season fifteen is worth whatever
    # its prices have risen to. Comparing a £125m squad against the best £100m one made the
    # manager look 9.9 points BETTER than the optimum, which is not a compliment, it is a
    # broken comparison. Same reasoning as post_squad's `fresh` branch.
    cost = sum(cost_of[i] for i in ids)
    if budget_source == "gw1 starting budget":
        try:
            declared = int(round(float(body.get("bank", 0)) * 10))
        except (TypeError, ValueError):
            declared = 0
        budget = max(budget, cost + max(declared, 0))

    ctx = get_ctx()
    # best_squad runs the MILP (~1.6s). On the event loop that is every other request in the
    # process stopped for its duration — see test_no_async_route_does_slow_work_on_the_event_loop.
    def _rate():
        with db.session() as c2:
            return advisor.best_squad(c2, gw, ctx=ctx, horizon=RATE_HORIZON, budget=budget,
                                      compare_to=ids, sell_values=sells)
    res = await run_in_threadpool(_rate)
    yours = res.get("yours") or {}
    # ⚠ BOTH dicts have a "projected": the top level is the OPTIMUM's, `yours` is this squad's.
    # Spreading `yours` last is deliberate — `projected` must mean "yours" to the page — so the
    # optimum is renamed to `best` here rather than left to collide silently.
    return {"horizon": res["horizon"], "gws": res["gws"], "best": res["projected"],
            "budget_source": budget_source, "cost": cost, "budget": budget, **yours}


@app.post("/api/swap-options", dependencies=[Depends(require_csrf)])
async def api_swap_options(request: Request):
    """Which of the manager's fifteen could make way for an incoming player."""
    body = await request.json()
    with db.session() as conn:
        user = require_user(request, conn)
        rows = conn.execute(
            """SELECT p.id, p.position, p.now_cost, t.short_name AS team
                 FROM player p JOIN team t ON t.id=p.team_id""").fetchall()
        gw = current_gw(conn)
        budget, source = manager_budget(conn, user["id"], gw)
        sells = owned_sell_values(conn, user["id"], gw)
    players = squad_rules.from_rows(rows, sell_values=sells)
    picked = {int(x) for x in body.get("player_ids", []) if int(x) in players}
    incoming = int(body.get("incoming", 0))
    if incoming not in players:
        return JSONResponse({"error": "unknown player"}, status_code=400)
    return squad_rules.swap_options(players, picked, incoming, budget=budget)


@app.post("/api/suggest-squad", dependencies=[Depends(require_csrf)])
async def api_suggest_squad(request: Request):
    """Build a squad, optionally around the manager's own choices.

    `lock` keeps players they have already picked, `ban` excludes players they
    do not want, and `different_from` makes the answer differ from squads
    already offered — so two colleagues do not end up with the same fifteen.
    """
    body = {}
    try:
        body = await request.json()
    except Exception:
        pass                                   # plain click, no options
    horizon = int(body.get("horizon", 6))

    with db.session() as conn:
        user = require_user(request, conn)
        gw = current_gw(conn)
        budget, source = manager_budget(conn, user["id"], gw)
    ctx = get_ctx()
    last = max(ctx.fixtures_by_gw) if ctx.fixtures_by_gw else gw
    gws = list(range(gw, min(gw + horizon, last + 1)))
    xpts = {g: pj.project_gw(ctx, g) for g in gws}
    players = {pid: {"position": r.position, "team_id": r.team_id, "now_cost": r.price}
               for pid, r in ctx.rates.items()}

    lock = {int(x) for x in body.get("lock", []) if int(x) in players}
    ban = {int(x) for x in body.get("ban", []) if int(x) in players}
    prev = [[int(x) for x in sq] for sq in body.get("different_from", [])]

    rng = random.Random()
    first_gw = (gw <= 1)

    # Gameweek 1 has no form, no minutes and no confirmed line-ups, so chasing
    # the last fraction of a projected point is false precision. Offer varied
    # squad shapes instead. From GW2 there is real data, so maximise properly.
    shape_name, pos_budget = None, None
    if first_gw and not lock:
        shape_name = rng.choice(list(opt.ARCHETYPES))
        pos_budget = opt.archetype_bounds(opt.ARCHETYPES[shape_name], budget)

    if "reserve" in body:
        reserve = int(round(float(body["reserve"]) * 10))
    elif first_gw:
        reserve = rng.randint(*RESERVE_RANGE)
    else:
        reserve = DEFAULT_RESERVE
    reserve = max(0, min(reserve, 200))
    spendable = max(400, budget - reserve)

    # Everyone else's squads for this gameweek, so nobody gets a copy of
    # someone else's team. A seed alone only makes a clash unlikely; this makes
    # it impossible.
    with db.session() as conn:
        others = others_squads(conn, user["id"], gw)
    prev = prev + others

    def solve():
        """The blocking half: ~1.6s of solver, off the event loop.

        With one worker and this running on the loop, a single manager clicking
        Suggest froze every other colleague's page for the whole solve —
        measured at 1.6s, and it is exactly the moment before a deadline when
        everyone clicks at once.

        With enough managers the constraints can genuinely conflict. Rather than
        fail, drop the oldest rivals' squads one at a time and say so.
        """
        for drop in range(len(prev) + 1):
            use = prev[drop:] if drop else prev
            try:
                # Fresh randomness every call, so clicking again really reshuffles.
                return opt.build_squad(players, xpts, gws, budget=spendable,
                                       locked=lock, banned=ban, different_from=use,
                                       pos_budget=pos_budget,
                                       min_spend=spendable - 30,
                                       seed=rng.random(),
                                       jitter=0.05 if first_gw else 0.015), drop
            except opt.Infeasible:
                continue
        return None, 0

    res, relaxed = await run_in_threadpool(solve)
    if res is None:
        return JSONResponse(
            {"ok": False,
             "error": "No legal squad fits those choices — try unlocking a player."},
            status_code=400)

    with db.session() as conn:
        save_suggestion(conn, user["id"], gw, res["squad"])

    return {"ok": True, "squad": res["squad"], "cost": res["cost"], "gws": gws,
            "budget": budget, "budget_source": source, "locked": sorted(lock),
            "projected": round(res["objective"] or 0, 1),
            "rivals_avoided": len(prev) - relaxed, "relaxed": relaxed,
            "shape": shape_name, "in_bank": budget - res["cost"],
            "mode": "variety (GW1 has no form to go on)" if first_gw
                    else "maximising projected points"}


LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@app.post("/admin/refresh")
def refresh(request: Request):
    """Rebuild the cached projection context. Callable from this machine only.

    scripts/daily_update.sh posts here over the loopback interface after syncing,
    so it cannot require a session — nobody is logged in at 02:30. But it changes
    server state and every other such route needs an account, and the threat
    model is explicitly a colleague on the same network. Restricting it to the
    loopback address keeps the nightly job working and takes it off the LAN.
    """
    host = request.client.host if request.client else ""
    if host not in LOOPBACK:
        raise HTTPException(status_code=403, detail="loopback only")
    return {"ok": True, "strength_source": get_ctx(force=True).strength_source}


@app.get("/api/freshness")
def api_freshness():
    """How current the data is, so the page can say so rather than imply it."""
    st = live.status()
    with db.session() as conn:
        r = conn.execute("SELECT MAX(updated_at) AS t FROM player").fetchone()
        recent = [dict(x) for x in conn.execute(
            """SELECT p.web_name AS name, t.short_name AS team,
                      s.now_cost, s.captured_at
                 FROM player_snapshot s
                 JOIN player p ON p.id = s.player_id
                 JOIN team t ON t.id = p.team_id
                ORDER BY s.captured_at DESC LIMIT 1""")]
    return {"prices_updated_at": r["t"] if r else None,
            "refresh_runs": st["runs"], "price_changes_seen": st["price_changes"],
            "last_error": st["last_error"], "interval_seconds": live.REFRESH_SECONDS,
            "latest_snapshot": recent[0] if recent else None}


@app.post("/api/refresh-now", dependencies=[Depends(require_csrf)])
def api_refresh_now(request: Request):
    """Force an immediate price pull — for when someone knows prices just changed."""
    with db.session() as conn:
        require_user(request, conn)
    res = live.run_once(on_change=lambda r: get_ctx(force=True))
    if res.get("ok"):
        get_ctx(force=True)
    return res


@app.get("/health")
def health():
    with db.session() as conn:
        n = conn.execute("SELECT COUNT(*) c FROM player").fetchone()["c"]
        users = conn.execute("SELECT COUNT(*) c FROM app_user").fetchone()["c"]
        gw = current_gw(conn)
    return {"ok": True, "players": n, "users": users, "next_gw": gw,
            "strength_source": get_ctx().strength_source}
