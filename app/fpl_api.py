"""Cached client for the unofficial FPL JSON API.

No key, no auth, no published rate limit — which means no guarantees. We are
polite: real User-Agent, disk cache with per-endpoint TTLs, and backoff on the
503s that FPL throws around deadline hour.

TTLs reflect how fast each endpoint actually moves:
  bootstrap-static  1h   (prices settle once a day at 01:30 BST, form drifts)
  fixtures          6h   (kickoff times shift for TV, rarely)
  element-summary   24h  (per-player history; only changes after a match)
  entry picks       5m   (a manager can edit right up to the deadline)
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

BASE = "https://fantasy.premierleague.com/api"
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "cache")

# A real User-Agent. FPL blocks the default python-urllib string.
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"

TTL = {
    "bootstrap-static": 3600,
    "fixtures": 21600,
    "element-summary": 86400,
    "entry": 300,
    "live": 60,
}


class FPLError(RuntimeError):
    pass


def _cache_path(key: str) -> str:
    safe = key.strip("/").replace("/", "_").replace("?", "_").replace("=", "-")
    return os.path.join(CACHE_DIR, f"{safe}.json")


def _ttl_for(path: str) -> int:
    for prefix, ttl in TTL.items():
        if prefix in path:
            return ttl
    return 3600


def _fetch(url: str, tries: int = 4) -> Any:
    """GET with backoff. FPL 503s under load; that is expected, not exceptional."""
    last = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last = e
            if e.code == 404:
                raise FPLError(f"404 {url}") from e
            # 429/503 -> back off and retry
            time.sleep(2 ** attempt)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            last = e
            time.sleep(2 ** attempt)
    raise FPLError(f"failed after {tries} tries: {url} ({last})")


def get(path: str, *, force: bool = False, allow_stale: bool = True) -> Any:
    """Fetch an API path, using the disk cache when it is fresh enough.

    On a network failure we fall back to stale cache rather than exploding —
    a slightly old projection beats no projection at 18:25 on deadline day.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    cp = _cache_path(path)
    ttl = _ttl_for(path)

    if not force and os.path.exists(cp) and (time.time() - os.path.getmtime(cp)) < ttl:
        with open(cp, "r", encoding="utf-8") as fh:
            return json.load(fh)

    try:
        data = _fetch(f"{BASE}/{path.lstrip('/')}")
    except FPLError:
        if allow_stale and os.path.exists(cp):
            with open(cp, "r", encoding="utf-8") as fh:
                return json.load(fh)
        raise

    tmp = cp + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    os.replace(tmp, cp)
    return data


# --- typed endpoint helpers -------------------------------------------------

def bootstrap(force: bool = False) -> dict:
    return get("bootstrap-static/", force=force)


def fixtures(force: bool = False) -> list[dict]:
    return get("fixtures/", force=force)


def element_summary(player_id: int, force: bool = False) -> dict:
    return get(f"element-summary/{player_id}/", force=force)


def entry(manager_id: int, force: bool = False) -> dict:
    return get(f"entry/{manager_id}/", force=force)


def entry_picks(manager_id: int, gw: int, force: bool = False) -> dict:
    """A manager's 15 for a gameweek. Returns 404 until that GW's deadline passes."""
    return get(f"entry/{manager_id}/event/{gw}/picks/", force=force)


def entry_history(manager_id: int, force: bool = False) -> dict:
    return get(f"entry/{manager_id}/history/", force=force)


def live(gw: int, force: bool = False) -> dict:
    return get(f"event/{gw}/live/", force=force)
