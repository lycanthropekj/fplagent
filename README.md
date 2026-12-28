# Professor xG

Office-network Fantasy Premier League assistant. Colleagues enter their squad,
the agent recommends transfers, captain and chip timing.

## Run

It runs as a systemd **user** service (same pattern as my other apps), already enabled:

    http://192.168.1.50:8600        # from any device on the office LAN

    systemctl --user status  fplagent          # is it up
    systemctl --user restart fplagent          # after a code change
    journalctl --user -u fplagent -f           # logs

`fplagent-sync.timer` runs `scripts/daily_update.sh` at 02:30 daily — sync,
reproject, then refresh the running app's cache. That last step matters: the app
holds the projection context in memory, so syncing without refreshing leaves
everyone looking at yesterday's numbers.

    systemctl --user list-timers fplagent-sync.timer
    systemctl --user start fplagent-sync.service   # run it now

`./run.sh` still works for a one-off foreground run on a machine without the
service installed.

## How it works

    scripts/sync.py      pull FPL data into SQLite (run daily — see below)
    app/projections.py   per-player, per-gameweek expected points
    app/optimizer.py     MILP over the real FPL constraints (CBC solver)
    app/advisor.py       turns projections into a weekly recommendation
    app/ingest.py        squad entry: form, screenshot (GPT-4o vision), manager ID

The model estimates each player's per-90 rates from up to three past seasons,
shrunk toward a positional prior so small samples do not run away, then scales
them by fixture difficulty and integrates the scoring rules — including the
defensive-contribution threshold, which is a per-match count, not an average.

The optimiser maximises expected points over a rolling 6-gameweek horizon under
the £100m budget, 2/5/5/3 quota and 3-per-club cap, and only takes a -4 hit when
the horizon gain genuinely exceeds it.

## Run sync daily

FPL never re-serves historical prices or ownership. `player_snapshot` is the only
record of price movement that will ever exist, so a day not synced is a day lost:

    crontab -e
    30 2 * * *  ./.venv/bin/python scripts/sync.py --history

## Known limitations

- **Team strength is derived from FDR** until FPL publishes real attack/defence
  ratings (they are all `0` in pre-season). FDR is one overall number, so a
  high-scoring leaky team is modelled worse than it should be. The code detects
  the real ratings and switches automatically — no change needed.
- **Pre-season minutes are guesswork.** Who starts is the weakest input in the
  whole model; `p_start` leans on last season's start rate and on price. The
  dashboard flags every player below 55% so you can overrule it.
- **Not yet validated against this season.** The backtest below runs against the
  archived 2025/26 season, so the model is validated on history but has never
  been scored against a gameweek it did not already know the answer to. Once
  gameweeks are played, `player_gw` fills up and that changes.
- **Chip advice is deliberately conservative** until double and blank gameweeks
  are confirmed, which does not happen until cup draws reshape the calendar.

## Accounts

Self-service: anyone on the office LAN opens the site and registers a username
and password. No admin sets anyone up.

Passwords are hashed with scrypt and a per-user salt — nothing stores or logs a
plaintext password. Failed logins are throttled (8 attempts, then a 5-minute
lockout per username). Sessions are signed cookies; the secret is generated once
and kept at `data/session_secret` mode 0600, so restarting the service does not
log everyone out.

**No route takes a user id from the URL.** Every page acts on whoever is in the
session, so there is no `/u/7` to edit into `/u/8`. Access control that relies on
remembering to check an id is access control that eventually gets forgotten.

## Forgotten passwords

There is no self-service reset — with no email there is nowhere to send one, and
resetting on something public like an FPL manager id would hand any colleague a
way into anyone's account.

Instead the first account is an admin, and **Settings → Manage accounts** issues a
one-time link for whoever is locked out. It works once, expires in 30 minutes, and
they choose their own password — the admin never sees it. Any outstanding link
dies the moment a password changes.

    ./.venv/bin/python scripts/set_admin.py --list           # who is an admin
    ./.venv/bin/python scripts/set_admin.py <name>           # grant
    ./.venv/bin/python scripts/set_password.py <name>        # last resort, at the machine

The last one exists for the case that has already happened once: the only admin
locking themselves out.

## Linking an FPL manager ID

Give a manager ID at signup or in Settings and the agent does the rest — it pulls
the squad and season record from FPL, nightly and on demand. The ID is validated
immediately and the team name read back, so a typo cannot slip through silently.
We never ask for anyone's FPL password; these are public read-only endpoints.

What is available depends on the season:

| endpoint | works | gives |
|---|---|---|
| `/entry/{id}/` | always | real name, team name |
| `/entry/{id}/history/` | always | per-GW points and rank (empty pre-season) |
| `/entry/{id}/event/{gw}/picks/` | only after a deadline | the actual 15 |

So before the first deadline a linked ID confirms the team and pulls history, but
the squad itself must come from the picker or a screenshot. From GW1 onward it is
fully automatic.

## Not exposed to the internet

LAN-only by design: no TLS, no email verification. A colleague on the network can
see traffic. Fine for an office mini-league, not fine anywhere else.

## Squad rules

`app/squad_rules.py` is the single definition of what a legal squad is —
£100.0m, 2/5/5/3, max 3 per club — and both the builder and the save path use
it. The browser asks `/api/squad-check` after every pick rather than working it
out itself, so there is one implementation and the tests cover it.

The subtle rule is affordability. "£16m remaining" does not mean £16m is
spendable: the slots still empty have to be filled too, so what you can actually
spend now is the budget minus the cheapest legal completion — and that
completion has to respect the club cap, or it is not a squad you could own.
The builder shows this as **Max for next pick**.

## Gameweek 1 is a different problem from Gameweek 2

Before a ball is kicked there is no form, no minutes data and no confirmed
line-ups. The backtest bears this out: pre-season the weakest input by far is
predicting who actually starts. Squeezing the last fraction of a projected point
out of a model that cannot see any of that is false precision.

So `Suggest a squad` behaves differently by gameweek:

- **GW1 — variety.** A random squad *shape* is drawn from `optimizer.ARCHETYPES`
  (balanced, solid at the back, midfield heavy, stars and scrubs, strong up top,
  spread the money), which sets a spend band per position. Every click gives a
  fresh squad.
- **GW2 onward — maximise.** No shape constraint, tighter tie-breaking, and the
  objective is simply projected points.

The shapes are kept close together on purpose. An earlier, wider set produced a
"big forwards" squad projecting **7% below** a balanced one — that is not
variety, it is handing someone a squad the model already thinks is worse. The
current set spans **2.0 points, about 1.1%**, which is inside the model's own
noise. Only three forwards can ever start, so heavy spending there buys less
than it appears to.

**No suggestion spends the full budget.** £0.3m–£1.5m is held back (adjustable
via *Keep back £*), because a squad costing exactly the budget leaves nothing for
a price rise or a quick swap.

**Every manager gets a different squad.** A random seed alone only makes a clash
unlikely, so the solver is also given every other manager's squad for that
gameweek — saved *and* merely suggested — and forced to differ from each by at
least 3 players. Measured across ten accounts: zero identical pairs, overlap
6–12 of 15.

**Re-jig my team** keeps the budget and reshuffles several players for a
different look, reporting the projected points before and after so the cost of
the reshuffle is visible.

## Backtesting

    python scripts/fetch_history.py --season 2025-26   # once
    python scripts/backtest.py --season 2025-26

Walk-forward: gameweek *n* is projected using only data from gameweeks `< n`,
and it calls the shipping `project_player_fixture` rather than a reimplementation,
so what gets validated is the model that actually runs. `tests/test_backtest.py`
enforces the no-look-ahead property directly — it corrupts every future gameweek
and asserts that no past projection moves.

**Read the headline, not the single-gameweek numbers.** Two things make
per-gameweek accuracy a misleading yardstick:

- Roughly 60% of any gameweek's rows are players who scored nothing, so most of
  a whole-pool correlation is just separating players from non-players.
- A starter's score predicts their *next* score at a rank correlation of about
  **0.04**. Single-gameweek FPL points are very nearly irreducible noise, and no
  model can post a high number against them.

So the harness reports the metric that matches how the model is used: accuracy
over the rolling multi-gameweek horizon the optimiser plans on. Both are printed,
with the single-gameweek section explicitly marked secondary.

Once this season has gameweeks played, the same harness runs against live data —
`player_gw` fills from `scripts/sync.py --history`.
