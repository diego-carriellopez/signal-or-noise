#!/usr/bin/env python3
"""Six real agents, each with its own account, ticked one day at a time.

Unlike `scripts/run_desk.py`, which runs a supervisor over vectorised return
streams, this holds actual positions in six `paper.Account` files under
data/desk/ and advances them a day at a time. Run on a timer it is a forward
record, not a backtest.

    python scripts/run_desk_live.py --backfill    # replay history into the accounts
    python scripts/run_desk_live.py --tick        # advance to today (the timer target)
    python scripts/run_desk_live.py --status      # what the six are holding now

--tick joins a live REST tail from fapi.binance.com onto the cached archive,
because data.binance.vision publishes monthly and the archive therefore lags by
up to a month. It then replays every missing day ONE AT A TIME, so reviews land
on the days they would have landed on. Pass --no-live to tick the cached panel
only (offline, or to reproduce a published run exactly).

The accounts and the backtest agree to under a basis point once costs are
removed; with costs the live desk runs slightly BELOW, because it pays to
rebalance price drift and the vectorised version does not. See
tests/test_livedesk.py.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from signal_or_noise import desk, livedesk

ROOT = Path(__file__).resolve().parent.parent
PANEL = ROOT / "data" / "_universe" / "panel_1d.pkl"


def load_closes(start: str | None):
    if not PANEL.exists():
        print(f"panel not built: {PANEL}", file=sys.stderr)
        raise SystemExit(2)
    c = pickle.loads(PANEL.read_bytes()).closes()
    return c.loc[start:] if start else c


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backfill", action="store_true")
    ap.add_argument("--tick", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--fresh", action="store_true",
                    help="delete existing account state first")
    ap.add_argument("--no-live", action="store_true",
                    help="--tick: cached panel only, no REST tail")
    a = ap.parse_args()

    if a.fresh:
        for p in livedesk.STATE_DIR.glob("*.json"):
            p.unlink()
            print(f"removed {p.name}")

    if a.status:
        st = livedesk.load_desk_state()
        rows = []
        for spec in desk.STRATEGIES:
            p = livedesk.agent_path(spec.name)
            if not p.exists():
                print(f"{spec.name}: no state -- run --backfill first")
                continue
            acc = livedesk.load_agent(spec.name)
            eq = acc.equity()
            rows.append((spec.name, eq, len(acc.positions),
                         acc.gross_exposure() / eq if eq else 0.0,
                         acc.ticks, len(acc.fills), acc.fees_paid, acc.last_tick,
                         "running" if st["live"][spec.name]
                         else st["status"][spec.name]))
        if rows:
            print(f"{'agent':<10s} {'equity':>9s} {'pos':>4s} {'gross':>6s} "
                  f"{'ticks':>6s} {'fills':>7s} {'fees':>8s}  {'last':<12s} state")
            print("-" * 92)
            for r in rows:
                print(f"{r[0]:<10s} {r[1]:>9.2f} {r[2]:>4d} {r[3]:>6.2f} "
                      f"{r[4]:>6d} {r[5]:>7d} {r[6]:>8.2f}  {str(r[7]):<12s} {r[8]}")
            print(f"\n  desk equity {sum(r[1] for r in rows):,.2f}"
                  f"   supervisor day {st['days']}, "
                  f"{len(st['reviews'])} reviews, last {st['last_date'] or 'never'}")
        return 0

    if a.backfill:
        closes = load_closes(a.start)
        print(f"backfilling {closes.shape[1]} symbols, {closes.shape[0]:,} days, "
              f"{closes.index[0].date()} -> {closes.index[-1].date()}")

        def prog(i, n, d):
            print(f"  {i:>5d}/{n}  {d}", flush=True)

        res, accts = livedesk.run_live(closes, progress=prog)
        s = res.summary()
        print(f"\n  reviews {s['reviews']}, scorecards {s['scorecards']}")
        print(f"  fired for risk        {s['fired_for_risk']}")
        print(f"  fired for performance {s['fired_for_performance']}")
        print(f"  still running         {s['still_running']}")
        print(f"  desk return {s['desk_return']:+.1%}")
        print(f"\n  state written to {livedesk.STATE_DIR}")
        return 0

    if a.tick:
        closes = load_closes(None)
        if not a.no_live:
            try:
                closes, info = livedesk.extend_with_live(closes)
            except livedesk.SeamError as e:
                print(f"live tail unusable: {e}", file=sys.stderr)
                return 4
            note = ("DISAGREES" if info["disagrees"] else "agree")
            print(f"archive to {info['cached_end']}, live tail "
                  f"{info['tail_start']} -> {info['tail_end']}; "
                  f"{info['overlap_days']} overlapping days {note} "
                  f"(max rel. diff {info['max_rel_diff']:.2e}); "
                  f"+{info['added_days']} days")
            if info["disagrees"]:
                # The overlap is the only check that the two sources describe
                # the same market. If they differ, stitching them invents a
                # price history, so stop rather than trade on it.
                print("archive and live tail disagree on shared bars -- "
                      "refusing to stitch", file=sys.stderr)
                return 4

        # catch_up, not one tick: the archive can lag by weeks, and each
        # missing day has to be supervised on its own numbers.
        try:
            batches, reviews = livedesk.catch_up(closes)
        except livedesk.SeamError as e:
            print(str(e), file=sys.stderr)
            return 4

        ticks = batches[-1] if batches else livedesk.tick_desk(closes)[0]
        if len(batches) > 1:
            print(f"caught up {len(batches)} days")
        for t in ticks:
            if t.skipped:
                print(f"{t.name:<10s} skipped: {t.skipped}")
            else:
                print(f"{t.name:<10s} {t.asof}  equity {t.equity:>9.2f}  "
                      f"gross {t.gross:>4.2f}  {t.fills:>3d} fills  "
                      f"${t.traded_notional:>8.2f} traded  ${t.fees:>5.2f} fees")
        for review in reviews:
            print(f"\n  review, day {review.day} ({review.date})")
            for c in review.cards:
                print(f"    {c.name:<10s} sharpe {c.sharpe:>+6.2f}  "
                      f"dd {c.dd_now:>+7.1%}  {c.status}")
            if review.fired:
                print(f"    TERMINATED: {', '.join(review.fired)}")
        advanced = [t for b in batches for t in b if not t.skipped]
        if not advanced:
            # Exit 3 the way scripts/run_agent.py does: every agent skipped
            # means the panel is stale or the day is already traded. systemd
            # records that as a failure, which is wanted -- a silently flat
            # day is the one failure mode a forward record cannot survive.
            print("nothing advanced -- stale panel or day already ticked",
                  file=sys.stderr)
            return 3
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
