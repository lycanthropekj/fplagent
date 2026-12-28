"""Getting a colleague's 15 into the system.

Three routes in, deliberately, because each fails where the others work:

  manager_id  exact, zero effort — but FPL returns nothing until a gameweek's
              deadline has passed, so it is useless in pre-season
  screenshot  convenient, works pre-season — but OCR guesses, so every pick is
              returned with a confidence and anything shaky is flagged
  form        always works, never wrong, most typing

Name matching is the sharp edge. FPL screenshots show `web_name` ("B.Fernandes",
"Virgil", "Gyökeres"), so that is matched first, with accents folded and
punctuation stripped. A match that is not confident is returned as a candidate
list for the human rather than silently guessed — a wrong player in a squad
poisons every recommendation that follows.
"""
from __future__ import annotations

import base64
import difflib
import json
import os
import re
import sqlite3
import unicodedata

from app import model_compat

VISION_MODEL = model_compat.MODEL


def normalise(name: str) -> str:
    """Fold accents, drop punctuation, lowercase. 'Gyökeres' -> 'gyokeres'."""
    s = unicodedata.normalize("NFKD", name or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^a-zA-Z\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def _variants(p: sqlite3.Row) -> set[str]:
    out = {normalise(p["web_name"])}
    if p["second_name"]:
        out.add(normalise(p["second_name"]))
        if p["first_name"]:
            out.add(normalise(f"{p['first_name']} {p['second_name']}"))
            # "B.Fernandes" style
            out.add(normalise(f"{p['first_name'][:1]} {p['second_name']}"))
    return {v for v in out if v}


def match_player(conn: sqlite3.Connection, raw: str, *, team_hint: str | None = None,
                 position_hint: int | None = None, cutoff: float = 0.72) -> dict:
    """Resolve a name to an FPL player id.

    Returns {'player_id', 'confidence', 'candidates'}. Confidence below ~0.9
    means a human should confirm.
    """
    target = normalise(raw)
    if not target:
        return {"player_id": None, "confidence": 0.0, "candidates": []}

    rows = conn.execute(
        """SELECT p.*, t.short_name AS team_short, t.name AS team_name
             FROM player p JOIN team t ON t.id = p.team_id"""
    ).fetchall()

    scored: list[tuple[float, sqlite3.Row, str]] = []
    for p in rows:
        if position_hint and p["position"] != position_hint:
            continue
        best_local = 0.0
        for v in _variants(p):
            if v == target:
                s = 1.0
            elif target in v or v in target:
                s = 0.90
            else:
                s = difflib.SequenceMatcher(None, target, v).ratio()
            best_local = max(best_local, s)
        # A club badge in the screenshot is strong evidence, and it is the only
        # thing that separates the two Palmers or the three Wilsons. Penalising
        # the non-matching clubs breaks the tie; a bonus on the matching one
        # cannot, because tied candidates are already at the 1.0 ceiling.
        if team_hint:
            hint = normalise(team_hint)
            if hint and hint not in (normalise(p["team_short"]), normalise(p["team_name"])):
                best_local *= 0.80
        scored.append((best_local, p, p["web_name"]))

    scored.sort(key=lambda x: -x[0])
    if not scored:
        return {"player_id": None, "confidence": 0.0, "candidates": []}

    top = scored[0]
    runner = scored[1][0] if len(scored) > 1 else 0.0
    # An ambiguous match (two near-equal names) is treated as low confidence
    # even when the top score is high.
    confidence = top[0] * (0.75 if (top[0] - runner) < 0.05 else 1.0)
    cands = [{"player_id": p["id"], "name": p["web_name"], "team": p["team_short"],
              "position": p["position"], "cost": p["now_cost"], "score": round(s, 3)}
             for s, p, _ in scored[:5]]
    return {
        "player_id": top[1]["id"] if top[0] >= cutoff else None,
        "confidence": round(confidence, 3),
        "candidates": cands,
    }


VISION_PROMPT = """You are reading a Fantasy Premier League squad screenshot.

Extract EVERY player shown — there should be 15 (11 on the pitch, 4 on the bench).
Return strict JSON, no prose:

{
  "players": [
    {"name": "...", "team": "...", "is_bench": false, "is_captain": false, "is_vice": false}
  ],
  "bank": 1.5,
  "team_value": 100.2
}

Rules:
- "name" exactly as printed on the shirt/card. Do not expand or correct it.
- "team" only if a club badge or abbreviation is legible, else null.
- Mark the captain (armband or "C") and vice ("V").
- The bottom row separated from the pitch is the bench.
- bank/team_value in millions if shown, else null.
"""


def parse_screenshot(image_bytes: bytes, *, api_key: str | None = None) -> dict:
    """Read a squad screenshot with GPT-4o vision. Returns the raw extraction."""
    from openai import OpenAI

    key = api_key or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY not set")
    client = OpenAI(api_key=key)

    b64 = base64.b64encode(image_bytes).decode("ascii")
    resp = model_compat.create(
        client,
        model=VISION_MODEL,
        response_format={"type": "json_object"},
        max_tokens=2000,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": VISION_PROMPT},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"}},
            ],
        }],
    )
    return json.loads(resp.choices[0].message.content)


def resolve_screenshot(conn: sqlite3.Connection, extraction: dict) -> dict:
    """Turn a raw extraction into resolved player ids plus anything doubtful."""
    picks, unresolved = [], []
    for item in extraction.get("players", []):
        m = match_player(conn, item.get("name", ""), team_hint=item.get("team"))
        entry = {
            "raw_name": item.get("name"),
            "player_id": m["player_id"],
            "confidence": m["confidence"],
            "candidates": m["candidates"],
            "is_bench": bool(item.get("is_bench")),
            "is_captain": bool(item.get("is_captain")),
            "is_vice": bool(item.get("is_vice")),
        }
        picks.append(entry)
        if m["player_id"] is None or m["confidence"] < 0.9:
            unresolved.append(entry)
    return {
        "picks": picks,
        "unresolved": unresolved,
        "bank": extraction.get("bank"),
        "team_value": extraction.get("team_value"),
        "count": len(picks),
    }


def from_manager_id(conn: sqlite3.Connection, manager_id: int, gw: int) -> dict:
    """Pull an exact squad from FPL. Only works after that gameweek's deadline."""
    from app import fpl_api
    data = fpl_api.entry_picks(manager_id, gw)
    picks = []
    for p in data.get("picks", []):
        picks.append({
            "player_id": p["element"],
            "slot": p["position"],
            "is_bench": p["position"] > 11,
            "is_captain": bool(p.get("is_captain")),
            "is_vice": bool(p.get("is_vice_captain")),
            "confidence": 1.0,
        })
    ent = data.get("entry_history", {})
    return {
        "picks": picks,
        "unresolved": [],
        "bank": (ent.get("bank") or 0) / 10.0,
        "team_value": (ent.get("value") or 0) / 10.0,
        "chip": data.get("active_chip"),
        "count": len(picks),
    }


# --- validation -------------------------------------------------------------

# The rules themselves live in squad_rules, so the builder and this saving path
# cannot disagree about what a legal squad is.
from app.squad_rules import BUDGET, MAX_PER_CLUB as MAX_PER_TEAM, QUOTA, SQUAD_SIZE


def validate_squad(conn: sqlite3.Connection, player_ids: list[int],
                   bank: int = 0, budget: int | None = None) -> list[str]:
    """FPL legality check for a squad being saved.

    Stricter than the builder's live check: this one also insists the squad is
    complete and every position exactly filled, because a half-built squad is
    fine to look at and not fine to store.
    """
    errs: list[str] = []
    if len(player_ids) != SQUAD_SIZE:
        errs.append(f"squad has {len(player_ids)} players, needs {SQUAD_SIZE}")
    if len(set(player_ids)) != len(player_ids):
        errs.append("squad contains duplicate players")
    if not player_ids:
        return errs

    qs = ",".join("?" * len(player_ids))
    rows = conn.execute(
        f"""SELECT p.id, p.web_name, p.position, p.now_cost, t.short_name AS team
              FROM player p JOIN team t ON t.id=p.team_id WHERE p.id IN ({qs})""",
        player_ids).fetchall()
    found = {r["id"] for r in rows}
    missing = set(player_ids) - found
    if missing:
        errs.append(f"unknown player ids: {sorted(missing)}")

    counts: dict[int, int] = {}
    per_team: dict[str, int] = {}
    total = 0
    for r in rows:
        counts[r["position"]] = counts.get(r["position"], 0) + 1
        per_team[r["team"]] = per_team.get(r["team"], 0) + 1
        total += r["now_cost"]

    names = {1: "goalkeepers", 2: "defenders", 3: "midfielders", 4: "forwards"}
    for pos, need in QUOTA.items():
        got = counts.get(pos, 0)
        if got != need:
            errs.append(f"{got} {names[pos]}, needs {need}")
    for team, n in per_team.items():
        if n > MAX_PER_TEAM:
            errs.append(f"{n} players from {team} — max is {MAX_PER_TEAM}")
    # From GW2 the ceiling is this manager's own squad value plus bank, not
    # everyone's opening £100.0m.
    ceiling = budget if budget is not None else BUDGET + bank
    if total > ceiling:
        errs.append(f"squad costs £{total/10:.1f}m, over budget by "
                    f"£{(total - ceiling)/10:.1f}m")
    return errs
