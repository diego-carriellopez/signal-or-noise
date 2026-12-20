"""Append today's book to the decay journal.

The journal is the only genuinely new evidence this project can still produce.
The audit is finished and its verdicts will not change; the open question is
whether the 30-day momentum signal -- real but unproven, Hansen SPA p = 0.44,
and sized at the ~27% its Deflated Sharpe supports -- decays once it is run
forward. `journal.decay_report` needs 20 days before it will say anything at
all, so the cost of not recording is measured in calendar time and cannot be
made up later.

Deliberately does not go through the console's HTTP endpoint: recording must
not depend on the server being up. It calls the same code the endpoint does.

`journal.record` replaces a same-day entry rather than appending a second one,
so re-running this is safe and a missed day can be caught up on (with the
caveat that it will use *today's* book, not that day's -- see --date-guard).
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signal_or_noise import book, journal, universe

ROOT = Path(__file__).resolve().parent.parent
PANEL_PKL = ROOT / "data" / "_universe" / "panel_1d.pkl"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--equity", type=float, default=10_000.0)
    ap.add_argument("--top-n", type=int, default=25)
    ap.add_argument("--note", default="")
    ap.add_argument("--date-guard", action="store_true",
                    help="refuse if the book's asof is not yesterday or today "
                         "(catches a stale panel silently recording old bars)")
    args = ap.parse_args()

    if not PANEL_PKL.exists():
        print(f"panel not built: {PANEL_PKL}\nrun: python scripts/build_panel.py", file=sys.stderr)
        return 2

    panel: universe.Panel = pickle.loads(PANEL_PKL.read_bytes())
    bk = book.build_book(panel, equity=args.equity, top_n=args.top_n)
    asof = pd.Timestamp(bk.asof)

    if not bk.positions:
        # An empty book is usually a stale panel, not a flat market: select_at
        # ranks over a trailing 30-day window and returns nothing when the panel
        # ends before it. Recording that as a decision would corrupt the journal.
        print(f"empty book at {asof.date()} -- refusing to record. "
              f"Panel may be stale; rebuild with scripts/build_panel.py", file=sys.stderr)
        return 3

    if args.date_guard:
        age = (pd.Timestamp.now(tz="UTC").normalize() - asof.normalize()).days
        if age > 1:
            print(f"book asof {asof.date()} is {age} days old -- refusing to record. "
                  f"Rebuild the panel.", file=sys.stderr)
            return 4

    journal.record(journal.from_book(bk, args.note))
    live = len([p for p in bk.positions if abs(p.weight) > 1e-9])
    rep = journal.decay_report()
    print(f"recorded {asof.date()}: {live} positions, conviction {bk.conviction:.1%}")
    print(f"journal now {rep.get('days', 0)} days -- {rep.get('status', '?')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
