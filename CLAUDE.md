# Professor xG — working notes

Office-LAN Fantasy Premier League assistant. FastAPI + SQLite + PuLP/CBC, single
uvicorn worker, systemd user service on `0.0.0.0:8600`. Started 2026-08-07.

`README.md` is the user-facing doc and `AUDIT_BRIEF.md` is the adversarial one —
it lists known weaknesses and is kept current on purpose. Read that before
trusting anything here.

## Layout

    app/projections.py   per-player, per-gameweek expected points — everything
                         downstream is only as good as this
    app/optimizer.py     MILP: build_squad, plan_transfers, pick_xi. _pool()
                         shortlists ~235 of 587 before solving
    app/squad_rules.py   THE definition of a legal squad. Budget, 2/5/5/3,
                         3-per-club, affordability, swaps
    app/advisor.py       weekly recommendation, squad watch, best-squad compares
    app/pricing.py       selling values (purchase + half the gain, rounded down)
    app/db.py            schema, additive MIGRATIONS, migrate_all()
    app/auth.py          scrypt passwords, login throttle, session secret, CSRF
                         tokens, one-time password-reset tokens
    app/main.py          routes, sessions, budget/squad orchestration
    app/live.py          10-minute background price/news refresh
    app/ingest.py        squad entry: picker / screenshot (GPT-4o) / manager ID

    scripts/make_source_doc.py  regenerate PROFESSOR_XG_SOURCE.md (the auditor pack).
                                Guards: every tracked source file must be in a group or
                                the build fails, and the text is secret-scanned before
                                writing. Run --write after any substantive change.
    scripts/sync.py             nightly full sync (also runs migrations)
    scripts/pool_check.py       pruned vs unpruned solve — exits non-zero on a gap
    scripts/set_password.py     set a password at the machine (getpass)
    scripts/set_admin.py        grant/revoke admin
    scripts/make_mock_squad_image.py   mock screenshot for the vision path

## Things that have bitten, and will again

- **`data/fpl.db` is not replaceable.** `player_snapshot` is append-only and FPL
  never re-serves historical prices. Back up before anything schema-shaped;
  `scripts/backup.sh` runs nightly and keeps them in `data/backups/`.
- **Verify against the live service, not just the suite.** Two real bugs this
  week passed every unit test: the reset page 500'd on a `_page` keyword
  collision, and screenshot upload had returned 502 since the build because the
  systemd unit set no `OPENAI_API_KEY`. Neither is visible from pytest.
- **Check the access log before believing a claim about state.** "I'm logged in"
  was wrong; `journalctl --user -u fplagent` showed the 403 that proved it.
- **`async def` routes run on the event loop.** Blocking work in one stops the
  whole process — `build_squad` is 1.6s, the vision call 9s. Use
  `run_in_threadpool`; a test enforces this.
- **The frontend has never been opened in a browser.** `AUDIT_BRIEF.md` §10.
  Anything touching a template or the builder's JS is unverified until clicked.
  The upload page HAS now been clicked (2026-08-19, throwaway instance on 8601 against a
  copy of the DB) and clicking found two bugs pytest could not: a `KeyError` on a result key
  that does not exist, and a rating comparison against a budget that could not afford the
  squad. **Run a copy on another port; never click against `data/fpl.db`.**
- **Restarting does not log anyone out** (the session secret is persisted), but a
  page open across a deploy carries a stale CSRF token and will bounce once.

## Deploy

    systemctl --user restart fplagent      # migrations run on boot
    curl -s localhost:8600/health
    .venv/bin/python -m pytest -q          # 160 tests, ~4s

`.env` holds `OPENAI_API_KEY` (mode 600, gitignored), read via `EnvironmentFile`
in the unit. Without it the screenshot path degrades and says so on the page.

## Audit

The package for an independent audit is `professor-xg-source.tar.gz` plus an audit
prompt. Rebuild it after any substantive change:
`./.venv/bin/python scripts/make_source_doc.py --write`.

⚠ Hand-assembling it did not survive contact with a changing repo. By 2026-08-19 the pack
was missing SEVEN files — `tests/test_service.py` (the entire service-layer suite), the
admin and password-reset templates, four scripts — so an auditor was reading a codebase
that did not exist, against a brief claiming a test count 56 short. The generator's
completeness guard exists for exactly that: a new file fails the build instead of being
quietly left out, and every exclusion has to be written down with a reason.

## A read screenshot now has somewhere to go (2026-08-19)

`ingest.py` calls the screenshot one of "three routes in". It wasn't one: `POST /me/upload`
read the image, resolved names to ids, returned JSON — and stopped. Nothing called
`save_squad`, `/me/build` prefills only from a *saved* squad, and the live DB had never held a
squad with `source='screenshot'`. A perfect 15/15 read still meant retyping fifteen players,
so the route cost an API call **and** the full typing. The tells that it was unfinished rather
than deliberate: `resolve_screenshot` extracted `is_captain`/`is_vice`/`is_bench`/`bank` that
nothing consumed, and `manager_sync.py` already contained the exact five lines of wiring.

Two buttons under the read: **Rate my build** and **Add to squad**.

- **The candidate list is no longer thrown away.** `resolve_screenshot` always returned the
  top 5 matches per pick and the template rendered only `candidates[0]` as text. Each row is
  now a `<select>`, so a shaky read is fixed in place instead of sending someone back to the
  picker. Both buttons stay disabled until all 15 resolve, with duplicates called out.
- **`POST /api/rate-squad`** rates a squad that has NOT been saved, because
  `advisor.best_squad(compare_to=[ids])` already answers exactly that for any list.
  Rated over **5 gameweeks**: this model was validated on the horizon its decisions use — it
  beats form over six and loses week-to-week, so a one-week verdict scores it where it is
  weakest.
- **One save path.** `post_squad` gained optional `captain_id`/`vice_id` (which `save_squad`
  has always accepted) rather than a second endpoint, so the budget arithmetic, `validate_squad`
  legality check and bank conservation are not reimplemented.

⚠ **Rate a squad against an optimum that could have BOUGHT it.** A screenshot belongs to
someone with no saved squad, so `manager_budget` returns the £100.0m starting budget while a
real fifteen is worth whatever prices have risen to. Comparing a £125m squad against the best
£100m one reported the manager **9.9 points ahead of the optimum** — not a compliment, a broken
comparison, and a flattering one, which in an advice tool is worse than useless. The route now
lifts the ceiling to the squad's own cost plus any bank the screenshot read, mirroring
`post_squad`'s `fresh` branch.

⚠ **`best_squad` returns `projected`, never `objective`** — `objective` is `build_squad`'s key,
one scope inside. And BOTH levels of its result carry `projected` (the optimum's at the top,
yours under `yours`), so the route renames the optimum to `best` rather than letting the spread
collide.

⚠ **`SLOW_CALLS` grew `best_squad` and `recommend`.** The event-loop guard greps a route's own
source for those names, so a route calling `best_squad` — which runs the MILP internally — used
to pass the check while blocking every other request. That is exactly this route's shape.

Both bugs above were found by CLICKING, after a green suite. Tests 153 → 160.
