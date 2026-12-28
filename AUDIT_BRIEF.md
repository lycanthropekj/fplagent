# Professor xG — audit brief

An office-LAN Fantasy Premier League assistant. Colleagues register, enter or
import their squad, and get transfer/captain/chip recommendations backed by a
projection model and a MILP optimiser.

Built 2026-08-07 in one session. ~6,200 lines Python + Jinja/JS. 160 tests pass.
**Written to be audited, so known weaknesses are stated rather than omitted.
Please attack the numbered "suspect areas" at the end first.**

Revised 2026-08-17: every item in §11 was worked before this package went out.
Items 3, 5, 8, 9 and 10 produced real defects, now fixed; item 4 was largely
refuted, though a worse bug sat beside it. Items 1, 2, 6 and 7 cannot be settled
until gameweeks are played, so each now records what evidence would settle it and
when that evidence arrives, rather than staying open-ended.
Each is annotated in place with what was measured. Treat those annotations as
claims like any other; the scripts and tests that produced them ship with the
code so you can re-run them rather than take them on trust.

---

## 1. Context that changes how you read this

- **The 2026/27 season has not started.** GW1 deadline is 2026-08-21 18:30 BST.
  Zero gameweeks played. Anything depending on current-season form, minutes or
  results is therefore untested against live data.
- **Single developer, single session, no code review.** No production history.
- **Threat model is a curious colleague on a LAN**, not an attacker. No TLS.

---

## 2. Stack

Python 3.12 · FastAPI + Jinja2 · SQLite (WAL) · PuLP/CBC for the MILP ·
OpenAI GPT-4o for screenshot OCR only · no frontend framework, vanilla JS ·
systemd user services · runs on `0.0.0.0:8600`.

## 3. Modules

| File | Lines | Responsibility |
|---|---|---|
| `app/main.py` | 832 | FastAPI routes, session auth, budget/squad orchestration |
| `app/backtest.py` | 540 | Walk-forward evaluation against completed seasons |
| `app/projections.py` | 484 | Per-player, per-gameweek expected points |
| `app/advisor.py` | 411 | Weekly recommendation, squad watch, best-squad comparisons |
| `app/optimizer.py` | 374 | MILP: build squad, plan transfers, pick XI |
| `app/db.py` | 312 | Schema + additive column migrations |
| `app/squad_rules.py` | 287 | FPL legality: budget, quotas, club cap, swaps |
| `app/ingest.py` | 261 | Squad entry: form / screenshot / manager ID; name matching |
| `app/manager_sync.py` | 183 | Pull squad + season record from FPL by manager ID |
| `app/auth.py` | 169 | scrypt passwords, login throttle, session secret |
| `app/live.py` | 142 | 10-minute background price/news refresh |
| `app/fpl_api.py` | 130 | Cached client for the unofficial FPL API |
| `app/pricing.py` | 99 | Selling values and per-manager budgets |

Scripts: `sync.py` (nightly full sync), `project.py`, `backtest.py`,
`fetch_history.py`, `sync_managers.py`, `backup.sh`, `daily_update.sh`.

## 4. Data model (SQLite, 17 tables)

Rows as at 2026-08-17: `player` 587 · `fixture` 380 · `projection` 22,306 ·
`player_season` 2,032 · `player_snapshot` 9,231 · `hist_gw` 29,747 (archived
2025/26 for backtesting) · `app_user` 2. The snapshot table grows every night and
is the only figure here that cannot be rebuilt if lost.

Design notes worth checking:
- `player_snapshot` is **append-only**; FPL never re-serves historical prices,
  so unsnapshotted data is unrecoverable.
- `squad_pick.purchase_cost` tracks what each manager paid, because FPL only
  exposes purchase price via the authenticated `/my-team/` endpoint (we
  deliberately never ask for anyone's FPL password).
- Historical seasons keyed on `(season, element)` + stable `code`, since FPL
  reassigns player ids every season.

## 5. The projection model

For each player × fixture:

```
xPts = appearance + goals + assists + clean_sheet + concede_penalty
     + defcon + saves + bonus + cards
```

- Per-90 rates from up to 3 past seasons, weighted 1.0 / 0.45 / 0.20, **shrunk**
  toward a positional prior with K = 10 ninety-minute periods.
- Fixture adjustment via team attack/defence multipliers.
- Clean sheet = `exp(-λ_against)` (Poisson zero).
- **Defensive contribution is a per-match threshold, not an average.** FPL's
  `defensive_contribution` is a raw action count (DEF: CBI+tackles; MID/FWD:
  +recoveries; verified arithmetically: Gabriel 239 CBI + 38 tackles = 277).
  Points are 2 iff the count clears 10 (DEF) or 12 (MID/FWD) *in that match*, so
  the model integrates a Poisson tail rather than comparing a season average.

## 6. The optimiser (PuLP/CBC)

- `build_squad` — 15 players, £100m (or the manager's real budget), 2/5/5/3,
  max 3 per club; XI re-picked *inside the same solve* for each gameweek of the
  horizon, so the squad is chosen knowing it will be rotated.
- `plan_transfers` — hit cost (-4) inside the objective, so a hit is only taken
  when the horizon gain exceeds it.
- Candidate pool pruned to ~235 of 587 by a union of four views (best outright,
  best per pound, cheapest outright, cheapest with a real start chance) to keep
  the MILP small. `scripts/pool_check.py` measures this against an unpruned solve.
- `build_squad` measures 1.6s and `plan_transfers` 0.6s against the live
  database; both run in a worker thread, not on the event loop.

## 7. Money model (the subtle part)

- GW1: everyone has exactly £100.0m.
- After that: **budget = squad selling value + bank**, which diverges per
  manager. Selling returns purchase price plus **half** of any gain, rounded
  down (`transfers_sell_on_fee = 0.5` per the API). Losses are taken in full.
- A player you already own counts against the budget at their **selling value**,
  not their listed price — otherwise a price rise turns a legal squad illegal.

## 8. Backtest (the honest bit)

Walk-forward against archived 2025/26 (29,747 player-gameweeks), reusing the
shipping `project_player_fixture` rather than a reimplementation. A test corrupts
every future gameweek and asserts no past projection moves.

| Metric | Model | Best baseline |
|---|---|---|
| Single-GW rank corr, all players | 0.679 | **0.735** (last-3-GW form) |
| **6-GW horizon, likely starters** | **0.349** | 0.236 (form) |
| 6-GW top-20 precision | **0.200** | 0.050 (form) |
| vs FPL's own `xP` (3 GWs only) | 0.697 | **0.811** (FPL wins) |

Two facts make single-gameweek numbers a poor yardstick: **63% of rows are
players who scored nothing**, and a starter's score predicts their next at
**ρ = 0.027**. The model is therefore scored on the multi-gameweek horizon the
optimiser actually plans over. Calibration is close (bias +0.14 to −0.06).

**FPL's own xP beat the model on the only 3 gameweeks the archive carries it.**
That is the one result pointing against the model and it has not been resolved.

## 9. Bugs found and fixed (indicative of the failure modes here)

1. **Team strength ratings are all `0` pre-season** → every attack/defence
   multiplier collapsed, giving all 587 players an identical 0.86 clean-sheet
   probability. Now falls back to FDR and auto-switches when FPL publishes.
2. **"Max for next pick" counted players already owned** → reported £15.5m when
   only £4.0m was spendable.
3. **Money destroyed on save** → a suggestion holds ~£1.5m back, but the save
   stored `bank = 0`, so budget silently fell to £98.5m. Hit two real users.
4. **Owned squad flagged over budget after price rises** (fixed by the selling
   value model in §7).
5. **Blank-gameweek count was `weeks − games`** → −1 blanks in a double.
6. **Header/cell misalignment in three separate tables** — one rendered 8 cells
   under 5 headers, so every number sat under the wrong heading.

## 10. Test coverage — 160 tests

`test_agent.py` (model, matching, optimiser, screenshot failure paths) ·
`test_service.py` (CSRF, route access control, refresher-thread survival,
event-loop blocking) · `test_squad_rules.py` (legality,
affordability, swaps) · `test_pricing.py` (selling rule, money conservation) ·
`test_auth.py` (hashing, throttle, enumeration) · `test_backtest.py`
(statistics, **no-look-ahead**).

**Not covered:** almost anything in the browser. The squad builder, swap flow and
totals rows are verified by parsing rendered HTML and by running the shipped JS
under Node — never in a real browser, never by a human clicking.

The one exception is the screenshot upload page, driven in a real browser on
2026-08-19 against a copy of the database. It is worth knowing what that caught with a
green suite: a `KeyError` on the first click (the route read a result key that exists one
scope further in), and a rating that compared a £125m squad against the best £100m one and
reported the manager *ahead* of the optimum. **Neither was reachable from pytest, and the
second returned a plausible number rather than an error** — which is the failure mode to
assume for every page still in the "not covered" list.

---

## 11. Suspect areas — please attack these first

1. **Minutes / start probability is the weakest input by far.** Pre-season
   `p_start` leans on last season's start rate and on price as a role proxy.
   Everything downstream multiplies by it. It is almost certainly the largest
   source of error and has never been validated.
   *Cannot be closed before a ball is kicked. What would settle it: after ~5
   gameweeks, score predicted `p_start` against who actually started, as a
   Brier score and a calibration curve, split by price band and by whether the
   player is a new signing. Available from GW5, once `player_gw` has rows.*
2. **Team strength currently comes from FDR**, a single 1–5 number, so attack
   and defence move together. A high-scoring leaky side is modelled badly.
   *What would settle it: FPL publishes real attack/defence ratings once the
   season starts — the code already detects them and switches. Compare projections
   under FDR against the same fixtures under the published ratings; the size of
   the disagreement is the size of the problem. Check `/health` for
   `strength_source` flipping from `fdr` to `fpl_ratings`.*
3. **`_pool()` prunes ~590 players before the MILP.** *Investigated 2026-08-17
   and it was dropping players who belonged in the optimum — up to 0.58 points
   (0.50%), only above £100.0m or over long horizons. Fixed, and
   `scripts/pool_check.py` now measures pruned against unpruned on demand; it
   reports 0.00% across six scenarios. Re-run it rather than trusting this
   paragraph.*
4. **The projection context is cached process-wide** and rebuilt on price change.
   *Investigated 2026-08-17. The race feared here does not exist: the rebuild
   assigns a finished object, so a reader gets the old context or the new one,
   and a rebuild costs 0.02s. The real defect in this area was that an exception
   in the rebuild callback escaped and killed the refresher thread outright,
   after which prices stopped updating with no error reported. Fixed. Staleness
   generally is still worth attacking.*
5. **`squad_watch` suggested upgrades on price and position alone**, never
   checking the 3-per-club cap, so it could recommend a transfer the game
   forbids. *Confirmed by test and fixed 2026-08-17; it now goes through
   `squad_rules.can_swap`. It was latent — replaying the old rule over both live
   squads produced no illegal suggestions at current prices.*
6. **No season simulation.** The model is validated per-player; the *agent* —
   transfers, hits, chips over 38 gameweeks — has never been simulated end to
   end. There is no "this would have scored X last season" number.
   *This one needs no live data and is the largest unclaimed piece of evidence
   in the project: the 2025/26 archive is already in `hist_gw` (29,747 rows), so
   the agent could be run through that season making its own weekly decisions.
   Not attempted here for want of time, not for want of data.*
7. **Chip strategy is close to a stub.** It correctly says "hold" pre-season,
   but the double/blank logic has never run against a real DGW.
   *What would settle it: the first real double or blank gameweek, which cup
   draws do not produce until well into the season. Until then the "hold" answer
   is correct for the wrong reason — it has never had an alternative to reject.*
8. **The screenshot path has never been tested with a real screenshot.**
   *Largely closed 2026-08-17, with one honest gap. Run end to end against a
   mock 'Pick Team' image (`scripts/make_mock_squad_image.py`): all 15 players
   read, captain and vice correct, all four bench flags correct, bank and squad
   value pulled from the header, zero unresolved, and the JSON contract matched
   (`players`, `bank`, `team_value`). The deliberately illegal mock squad was
   then correctly rejected by `validate_squad` — 5 from one club, over budget.
   The failure paths are unit-tested without an API call: a hallucinated name, an
   ambiguous read, a malformed extraction, a duplicate.*
   *The gap: a synthetic image cannot show whether the model reads a **real** FPL
   screenshot, with shirt badges, fixture chips, price overlays and mobile crops.
   That remains unverified and is worth attacking.*
   *Also found and fixed: **the deployed service had no `OPENAI_API_KEY`**, so
   this path had returned 502 for every user since the build. The unit now reads
   an EnvironmentFile, and the page says so if the key is ever missing again.
   The call measures ~9s, which is why it no longer runs on the event loop.*
9. **Auth:** session cookie is `same_site=lax`, `https_only=False`, 30-day
   expiry, and the login throttle is in-process memory, so it resets on restart
   and would not work across workers. *A CSRF rejection also used to return a
   bare JSON 403 to a browser — a real login died that way, on a blank page with
   nothing to click — so a rejected form now redirects to a fresh page that
   explains itself, while JSON callers still get JSON.* *Two items here are closed as of
   2026-08-17: `/admin/refresh` took no session at all and is now restricted to
   the loopback address the nightly job calls from; and **CSRF tokens** now guard
   all thirteen state-changing routes, minted in `auth.py` and checked by one
   dependency. The cookie flags and the throttle stand as accepted LAN-only
   tradeoffs — attack them if you disagree, but say what the attack is.*
10. **Concurrency:** SQLite WAL with a single uvicorn worker.
    *Investigated 2026-08-17 and the premise was wrong in an interesting way.
    There is no race between the separate `db.session()` blocks in suggest-squad,
    because six routes are `async def` and therefore run on the event loop, so
    requests cannot interleave at all — they serialise. But that is a worse
    problem than the one suspected: measured, `build_squad` blocks for 1.6s,
    `plan_transfers` 0.6s, and the screenshot parse is a network round trip, and
    while any of them runs **every other colleague's page waits**. Those three now
    run via `run_in_threadpool`; a test fails if a new async route reintroduces
    it. `/me/squad` was on this list too and is fine — its read and write already
    share one session. Still worth attacking: what happens when two managers
    write at the same instant now that they genuinely can.*

## 12. Explicitly out of scope / accepted

- LAN-only, no TLS, no email verification. **"No password reset" was on this list
  until 2026-08-17, when the owner forgot his own password and was locked out of
  the tool four days before the deadline.** An accepted tradeoff that has already
  caused an outage is not a tradeoff, it is an open defect. Now **fixed**: an
  admin issues a one-time reset link from `/me/admin` and the user sets their own
  password, so nobody but that user ever knows it. Tokens are stored hashed,
  expire in 30 minutes, spend on first use, and die when any password changes.
  `scripts/set_password.py` remains for the case that has already happened — the
  only admin locking themselves out. **Worth attacking:** this is the one part of
  the system that can take over an account, it went in on the same day as the
  audit, and it carries no TLS on the wire.
- Objective is raw expected points — no ownership or rank terms (owner's call).
- GW1 deliberately trades optimality for variety (squad "shapes" span ~1.1% of
  projected points); from GW2 it maximises points.
- Suggestions are randomised per click and forced to differ between managers by
  ≥3 players, so a mini-league does not become a league of clones.
