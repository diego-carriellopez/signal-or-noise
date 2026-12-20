"""Run the autonomous paper trader: one scheduled tick, or a replay over history.

    python scripts/run_agent.py --tick                 # advance one day (the timer runs this)
    python scripts/run_agent.py --replay-from 2024-01-01 --reset
    python scripts/run_agent.py --status
    python scripts/run_agent.py --resume-trading       # clear a drawdown halt

Replay drives the same engine as the live tick, from the cached archive, and
charges that day's real funding from data/funding/. Replayed points are marked
so they never pass for forward evidence.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import os
import pickle
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signal_or_noise import agent, data, paper

ROOT = Path(__file__).resolve().parent.parent
PANEL_PKL = ROOT / "data" / "_universe" / "panel_1d.pkl"


@contextlib.contextmanager
def account_lock(state: Path, wait: bool = False):
    """Serialise writers to one account file.

    The timer-driven tick and a manually started replay both write the same
    JSON. On 2026-12-18 they overlapped: the tick advanced the account at
    00:25 and a replay that was still running saved over it at 00:38, losing
    that day. Whoever holds the lock wins; the other exits rather than
    silently clobbering a track record.
    """
    state.parent.mkdir(parents=True, exist_ok=True)
    lock_path = state.with_suffix(state.suffix + ".lock")
    fh = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fh, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fh)
        raise SystemExit(
            f"another run_agent holds {lock_path.name}; refusing to write "
            f"{state.name} concurrently"
        )
    try:
        yield
    finally:
        fcntl.flock(fh, fcntl.LOCK_UN)
        os.close(fh)


def funding_table(symbols, start, end) -> pd.DataFrame:
    """Daily funding per symbol from the archive: the 8-hourly rates summed."""
    cols = {}
    for s in symbols:
        try:
            f = data.load_funding(s, start, end)
        except Exception:
            continue
        if f is None or f.empty:
            continue
        cols[s] = f["funding_rate"].groupby(f.index.normalize()).sum()
    return pd.DataFrame(cols).sort_index() if cols else pd.DataFrame()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tick", action="store_true", help="advance one day, live")
    ap.add_argument("--replay-from", default=None, metavar="YYYY-MM-DD")
    ap.add_argument("--replay-to", default=None, metavar="YYYY-MM-DD")
    ap.add_argument("--reset", action="store_true", help="start a fresh account first")
    ap.add_argument("--initial", type=float, default=10_000.0)
    ap.add_argument("--top-n", type=int, default=25)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--resume-trading", action="store_true",
                    help="clear a drawdown halt. Deliberately manual: an "
                         "automated loop that can un-halt itself after "
                         "losing a quarter of its capital is the failure "
                         "the halt exists to prevent.")
    ap.add_argument("--force", action="store_true")
    # Both overridable so an experiment can run a different universe into a
    # different account without touching the live one.
    ap.add_argument("--panel", type=Path, default=None)
    ap.add_argument("--state", type=Path, default=None)
    args = ap.parse_args()

    panel_pkl = args.panel or PANEL_PKL
    state = args.state or paper.STATE
    if not panel_pkl.exists():
        print(f"panel not built: {panel_pkl}", file=sys.stderr)
        return 2

    # --status only reads, so it takes no lock and never blocks a run.
    if args.status:
        acct = paper.load(state, initial=args.initial)
        print(f"equity    {acct.equity():,.2f}   (from {acct.initial:,.2f})")
        print(f"realised  {acct.realised:,.2f}   unrealised {acct.unrealised():,.2f}")
        print(f"positions {len(acct.positions)}  ticks {acct.ticks}  last {acct.last_tick or '-'}")
        print(f"fees      {acct.fees_paid:,.2f}   funding {acct.funding_paid:,.2f}")
        from signal_or_noise import risk as risk_mod
        if acct.high_water > 0:
            dd = risk_mod.drawdown(acct.equity(), acct.high_water)
            print(f"highwater {acct.high_water:,.2f}   drawdown {dd*100:.2f}%")
        else:
            # The risk layer post-dates this account. The mark is set by the
            # next tick; reporting a 0.00% drawdown against a high water of
            # zero would read as "no drawdown" rather than "not yet measured".
            print("highwater not set yet -- the next tick establishes it "
                  "(the risk layer post-dates this account)")
        if acct.halted:
            print(f"HALTED at {acct.halted_at}: {acct.halt_reason}")
            print("  clear with: scripts/run_agent.py --resume-trading")
        return 0

    if args.resume_trading:
        with account_lock(state):
            acct = paper.load(state, initial=args.initial)
            if not acct.halted:
                print("not halted; nothing to clear")
                return 0
            was = acct.halt_reason
            acct.halted, acct.halt_reason, acct.halted_at = False, "", ""
            acct.high_water = acct.equity()   # reset the mark, not the history
            acct.save(state)
            print(f"halt cleared (was: {was})")
            print(f"high-water mark reset to current equity {acct.equity():,.2f}")
            return 0

    with account_lock(state):
        return _run(args, panel_pkl, state)


def _run(args, panel_pkl: Path, state: Path) -> int:
    if args.reset and state.exists():
        state.unlink()
    acct = paper.load(state, initial=args.initial)

    panel = pickle.loads(panel_pkl.read_bytes())

    if args.replay_from:
        start = pd.Timestamp(args.replay_from, tz="UTC")
        last = max(d.index[-1] for d in panel.bars.values())
        end = pd.Timestamp(args.replay_to, tz="UTC") if args.replay_to else last
        days = pd.date_range(start, min(end, last), freq="D", tz="UTC")
        print(f"replaying {len(days)} days {days[0].date()} -> {days[-1].date()}", flush=True)

        fund = funding_table(panel.symbols, str(start.date()), str((end + pd.Timedelta(days=2)).date()))
        ok = skipped = 0
        for i, d in enumerate(days):
            rates = {}
            if not fund.empty:
                row = fund.loc[fund.index <= d]
                if len(row):
                    rates = {k: v for k, v in row.iloc[-1].items() if pd.notna(v)}
            try:
                agent.tick(acct, panel, top_n=args.top_n, asof=d, use_live=False,
                           mode="replay", reason="replay", funding_rates=rates)
                ok += 1
            except agent.TickRefused:
                skipped += 1
            if i % 90 == 0 and i:
                print(f"  {d.date()}  equity {acct.equity():,.0f}", flush=True)
        acct.save(state)
        print(f"\nreplayed {ok} days ({skipped} skipped)")
        print(f"equity {acct.equity():,.2f} from {acct.initial:,.2f} "
              f"| fees {acct.fees_paid:,.2f} | funding {acct.funding_paid:,.2f}")
        return 0

    if args.tick:
        try:
            r = agent.tick(acct, panel, top_n=args.top_n, force=args.force)
        except agent.AlreadyTraded as e:
            # Not a failure: the day is done. A scheduler retrying after a
            # missed run should see success, not a red unit.
            print(f"nothing to do: {e}")
            return 0
        except agent.TickRefused as e:
            print(f"tick refused: {e}", file=sys.stderr)
            return 3
        acct.save(state)
        print(f"{r['asof']}: {len(r['fills'])} fills, equity "
              f"{r['equity_before']:,.2f} -> {r['equity_after']:,.2f} ({r['change']:+,.2f})")
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
