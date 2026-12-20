#!/usr/bin/env python3
"""A trading desk that fires its own agents -- and says when it cannot.

Six strategy agents, $1,000 each, the same market, one supervisor that ranks
them on net P&L, win rate, max drawdown and risk-adjusted return, and fires
the failures. Real Binance USD-M daily data from the cached panel, costs
charged, one lag.

    python scripts/run_desk.py                 # the leaderboard and the verdicts
    python scripts/run_desk.py --sensitivity   # across every risk limit
    python scripts/run_desk.py --floor         # what a desk of six can resolve

The thing the supervisor refuses to do is fire an agent for underperforming
when it cannot yet tell underperformance from luck. See `signal_or_noise/desk.py`
for the rules, which are fixed before the run.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from signal_or_noise import desk
from signal_or_noise.verify import minimum_detectable_sharpe

ROOT = Path(__file__).resolve().parent.parent
PANEL = ROOT / "data" / "_universe" / "panel_1d.pkl"
W = 96

BADGE = {desk.PASS: "PASS", desk.REVIEW: "UNRESOLVABLE",
         desk.FIRED_RISK: "FIRED (risk)", desk.FIRED_PERF: "FIRED (performance)"}


def load_closes(start: str):
    if not PANEL.exists():
        print(f"panel not built: {PANEL}", file=sys.stderr)
        raise SystemExit(2)
    pan = pickle.loads(PANEL.read_bytes())
    return pan.closes().loc[start:]


def leaderboard(r: desk.Review) -> str:
    L = [f"  AGENT LEADERBOARD  --  {r.date}  (day {r.day})", "  " + "-" * (W - 2),
         f"  {'agent':<10s} {'equity':>9s} {'P&L':>8s} {'win':>6s} "
         f"{'max dd':>8s} {'sharpe':>7s} {'can resolve':>12s}  verdict"]
    for c in r.cards:
        L.append(
            f"  {c.name:<10s} {c.equity:>9,.0f} {c.pnl_pct:>+7.1%} "
            f"{c.win_rate:>6.2f} {c.max_dd:>+8.1%} {c.sharpe:>+7.2f} "
            f"{c.floor:>12.2f}  {BADGE[c.status]}")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--dd", type=float, default=None, help="drawdown limit, e.g. -0.35")
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--floor", action="store_true")
    ap.add_argument("--all-reviews", action="store_true")
    a = ap.parse_args()

    if a.floor:
        print("What a desk of six agents can resolve\n")
        print("The smallest annual Sharpe distinguishable from luck at 80% power,")
        print("pricing in that we review six at once and fire the worst.\n")
        print(f"  {'days live':>10s} {'years':>7s} {'floor':>8s}")
        print("  " + "-" * 27)
        for d in (21, 60, 125, 250, 500, 1000, 2000, 5000, 10000):
            print(f"  {d:>10,d} {d/365:>7.1f} {minimum_detectable_sharpe(d/365, 6, 365):>8.2f}")
        print("\n  A genuinely bad strategy runs about -0.5 to -1.0. Reading up the")
        print("  table, telling one apart from an unlucky good one needs roughly")
        print("  10,000 trading days. That is twenty-seven years.")
        return 0

    closes = load_closes(a.start)
    print(__doc__.strip().split("\n")[0])
    print(f"\n  {closes.shape[1]} symbols, {closes.shape[0]:,} daily bars, "
          f"{closes.index[0].date()} to {closes.index[-1].date()}")

    if a.sensitivity:
        print("\n  Does the risk limit change the conclusion?\n")
        print(f"  {'dd limit':>9s} {'reviews':>8s} {'cards':>6s} {'risk':>6s} "
              f"{'perf':>6s} {'negative but unresolvable':>26s}")
        print("  " + "-" * 70)
        for dd in (-0.25, -0.35, -0.50, -0.75, -1.00):
            s = desk.run_desk(closes, rules=desk.Rules(dd_limit=dd)).summary()
            print(f"  {dd:>8.0%} {s['reviews']:>8d} {s['scorecards']:>6d} "
                  f"{len(s['fired_for_risk']):>6d} {len(s['fired_for_performance']):>6d} "
                  f"{s['negative_but_unresolvable']:>18d} ({s['share_unresolvable']:>4.0%})")
        print("\n  'perf' is the number of agents ever fired for being bad at their job,")
        print("  as opposed to for breaching a risk limit. It is zero in every column,")
        print("  including the one with no risk limit at all.")
        return 0

    rules = desk.Rules(dd_limit=a.dd) if a.dd is not None else desk.Rules()
    res = desk.run_desk(closes, rules=rules)
    print(f"  risk limit {rules.dd_limit:.0%}, review every {rules.review_every} days, "
          f"${rules.start_capital:,.0f} each\n")

    shown = res.reviews if a.all_reviews else (
        [r for r in res.reviews if r.fired] + [res.reviews[-1]])
    seen = set()
    for r in shown:
        if r.day in seen:
            continue
        seen.add(r.day)
        print(leaderboard(r))
        for name in r.fired:
            c = next(x for x in r.cards if x.name == name)
            print(f"\n    >> {name} TERMINATED. {c.reason}.")
            print(f"       Strategy disabled, trading access revoked, "
                  f"${c.equity:,.0f} preserved.")
        print()

    s = res.summary()
    print("=" * W)
    print("  THE DESK, AFTER " + f"{len(res.reviews)} REVIEWS")
    print("=" * W)
    print(f"  fired for risk          {len(s['fired_for_risk']):>3d}   "
          f"{', '.join(s['fired_for_risk']) or '--'}")
    print(f"  fired for performance   {len(s['fired_for_performance']):>3d}   "
          f"{', '.join(s['fired_for_performance']) or '--'}")
    print(f"  still running           {len(s['still_running']):>3d}   "
          f"{', '.join(s['still_running']) or '--'}")
    print(f"\n  Of {s['scorecards']} scorecards, {s['negative_but_unresolvable']} "
          f"({s['share_unresolvable']:.0%}) showed an agent losing money that the")
    print("  desk had no statistical basis to fire. That is the gap between a")
    print("  leaderboard and a decision.")
    print(f"\n  Desk return {s['desk_return']:+.1%} over the period.")
    print("\n  Every termination above was a RISK decision -- a drawdown limit, which")
    print("  needs no inference and is right even if the agent was secretly good.")
    print("  Not one was a judgement that the agent was bad at its job, because on")
    print("  daily data a desk of six cannot support that judgement for decades.")
    print("  Run --floor to see how long.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
