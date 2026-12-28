#!/usr/bin/env python3
"""Score the projection model against a completed season.

  python scripts/backtest.py --season 2025-26
  python scripts/backtest.py --season 2025-26 --from-gw 10 --to-gw 38 --verbose

Walk-forward: gameweek n is projected using only data from gameweeks < n. The
first few gameweeks are skipped as burn-in, because before then the model has
essentially no within-season evidence to work from.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import backtest as bt, db


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "  n/a"
    return f"{x:.{nd}f}"


def verdict(model: float, best_baseline: float, name: str) -> str:
    if math.isnan(model) or math.isnan(best_baseline):
        return "inconclusive"
    d = model - best_baseline
    if d > 0.03:
        return f"model beats {name} by {d:+.3f}"
    if d < -0.03:
        return f"WORSE than {name} by {d:+.3f} — the model is not earning its complexity"
    return f"no better than {name} ({d:+.3f}) — within noise"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="2025-26")
    ap.add_argument("--from-gw", type=int, default=None)
    ap.add_argument("--to-gw", type=int, default=38)
    ap.add_argument("--top-n", type=int, default=20)
    ap.add_argument("--horizon", type=int, default=6, help="gameweeks the optimiser plans over")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--json", default=None, help="write the full result here")
    args = ap.parse_args()

    with db.session() as conn:
        n = conn.execute("SELECT COUNT(*) FROM hist_gw WHERE season=?",
                         (args.season,)).fetchone()[0]
        if not n:
            print(f"no data for {args.season} — run scripts/fetch_history.py first",
                  file=sys.stderr)
            return 1
        print(f"backtesting {args.season} ({n:,} player-gameweeks), walk-forward\n")

        def prog(gw, row):
            if args.verbose:
                print(f"  GW{gw:<3d} n={row['n']:<4d} "
                      f"model ρ={fmt(row['model_spearman'])} "
                      f"ppg ρ={fmt(row['ppg_spearman'])} "
                      f"rmse={fmt(row['model_rmse'],2)}")

        res = bt.evaluate(conn, args.season, args.from_gw, args.to_gw,
                          top_n=args.top_n, progress=prog)
        print("  scoring the multi-gameweek horizon the optimiser actually uses...")
        res["horizon"] = bt.evaluate_horizon(conn, args.season, horizon=args.horizon)
        res["ceiling"] = bt.persistence_ceiling(conn, args.season)
        bt.store_run(conn, res)

    h, ceil = res["horizon"], res["ceiling"]
    print(f"\n{'='*66}")
    print(f"HEADLINE — {h['horizon']}-gameweek totals, likely starters (n={h['n']:,})")
    print(f"{'='*66}")
    print("The optimiser maximises points over a rolling horizon, so this is the")
    print("number that decides whether it makes good transfers.\n")
    print(f"  {'model':22s} rank corr {fmt(h['model_spearman'])}   "
          f"RMSE {fmt(h['model_rmse'],2)} on a {h['mean_actual_total']:.0f}-pt mean")
    print(f"  {'last-3-GW form':22s} rank corr {fmt(h['form_spearman'])}")
    print(f"  {'points-per-90 to date':22s} rank corr {fmt(h['ppg_spearman'])}")
    print(f"  top-20 precision: model {fmt(h['model_top_n'])}  form {fmt(h['form_top_n'])}")
    print(f"\n  {verdict(h['model_spearman'], h['form_spearman'], 'form')}")

    a, s = res["all_players"], res["likely_starters"]
    print(f"\n{'-'*66}")
    print(f"SINGLE-GAMEWEEK DETAIL — {res['gameweeks_scored']} gameweeks "
          f"(GW{res['from_gw']}-{res['to_gw']}), {a['n']:,} player-gameweeks")
    print(f"{'-'*66}")
    print(f"Read these with care. {res['did_not_play_share']:.0%} of rows are players who")
    print("scored nothing, so most of the 'all players' correlation below is just")
    print("separating players from non-players, not ranking the ones who played.")
    print(f"And a starter's score predicts their NEXT score at only "
          f"rank corr {fmt(ceil['spearman'])} (n={ceil['n']:,}) —")
    print("so single-gameweek points are near-irreducible noise and no model,")
    print("however good, can post a high number on this metric.\n")

    print("RANK CORRELATION (Spearman) — does it order players correctly?")
    print(f"  {'':22s} {'all players':>12s} {'likely starters':>16s}")
    for label, key in (("model", "model_spearman"), ("points-per-90 to date", "ppg_spearman"),
                       ("last-3-GW form", "form_spearman"), ("price", "price_spearman")):
        print(f"  {label:22s} {fmt(a.get(key)):>12s} {fmt(s.get(key)):>16s}")

    print("\nERROR (lower is better)")
    print(f"  model  RMSE {fmt(a['model_rmse'],3)}   MAE {fmt(a['model_mae'],3)}")
    # points-per-90 is a rate, not a per-match points prediction, so its RMSE is
    # not comparable to the model's — it is a ranking baseline only.

    print(f"\nTOP-{args.top_n} PRECISION — of its top {args.top_n}, how many really were?")
    print(f"  model {fmt(a['model_top_n'])}   ppg {fmt(a['ppg_top_n'])}   "
          f"price {fmt(a['price_top_n'])}")

    x = res["vs_fpl_xp"]
    print("\nVERSUS FPL'S OWN xP")
    if x.get("gameweeks_with_xp"):
        print(f"  on the {x['gameweeks_with_xp']} gameweeks where the archive carries xP:")
        print(f"    model  ρ={fmt(x['model_spearman'])}  RMSE={fmt(x['model_rmse'],3)}  "
              f"top-{args.top_n}={fmt(x['model_top_n'])}")
        print(f"    FPL xP ρ={fmt(x['fplxp_spearman'])}  RMSE={fmt(x['fplxp_rmse'],3)}  "
              f"top-{args.top_n}={fmt(x['fplxp_top_n'])}")
    else:
        print(f"  {x.get('note')}")

    print("\nCALIBRATION — are players projected at N actually scoring N?")
    for c in res["calibration"]:
        bias = c["mean_actual"] - c["mean_predicted"]
        print(f"  projected {c['range']:>10s}  n={c['n']:>6,}  "
              f"predicted {c['mean_predicted']:5.2f}  actual {c['mean_actual']:5.2f}  "
              f"bias {bias:+.2f}")

    print("\nSINGLE-GAMEWEEK VERDICT (secondary — see the caveat above)")
    baselines = {"points-per-90": a.get("ppg_spearman"), "form": a.get("form_spearman"),
                 "price": a.get("price_spearman")}
    best_name = max(baselines, key=lambda k: (baselines[k] if baselines[k] is not None
                                              and not math.isnan(baselines[k]) else -9))
    print(f"  all players     : {verdict(a['model_spearman'], baselines[best_name], best_name)}")
    sb = {"points-per-90": s.get("ppg_spearman"), "form": s.get("form_spearman"),
          "price": s.get("price_spearman")}
    sbest = max(sb, key=lambda k: (sb[k] if sb[k] is not None and not math.isnan(sb[k]) else -9))
    print(f"  likely starters : {verdict(s['model_spearman'], sb[sbest], sbest)}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
        print(f"\nfull result -> {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
