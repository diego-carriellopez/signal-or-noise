"""Scope: is market making reachable from here?

Sections 4, 5, 8 and 11 all tested PREDICTION, and all failed. Market making is
the one remaining category of edge an individual is sometimes said to reach: you
are not forecasting anything, you are selling liquidity and being paid a spread
for inventory risk. This decides whether it is worth building, before building.

WHAT IS BEING ASKED
-------------------
Not "is there a spread" -- there always is. The question is whether the spread
SURVIVES adverse selection and fees for a participant with no latency advantage,
sitting on a home connection behind a consumer router.

PRE-REGISTERED DECISION RULE
-----------------------------
Written before the run. Symbols span the liquidity range of the agent's own
book, so this is not a search for the one that works.

  PROCEED to build a market-making agent only if, for at least one symbol:
    1. realized half-spread > maker fee (2.0bp), i.e. net > 0 per fill, AND
    2. that holds in the LARGEST trade-size bucket, not only the average.

  Criterion 2 is the one that matters and the reason this is cheap to settle.
  A maker at the front of the queue is filled by the next print of any size; a
  maker at the back is filled only when the queue ahead drains, which takes a
  large aggressive order. So the largest bucket is the honest proxy for what a
  slow participant actually gets filled on. A result that is positive on
  average and negative in the largest bucket is a latency rent, not an edge,
  and we are on the wrong side of it.

  STOP if criterion 2 fails everywhere: the edge belongs to whoever is at the
  front of the queue, and nothing in this project can put us there.

EXPECTED OUTCOME, stated before running: criterion 1 passes somewhere and
criterion 2 fails everywhere.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signal_or_noise import micro

# Spans the agent's own book from most to least liquid. Fixed before any
# number was computed.
SYMBOLS = ["BTCUSDT", "ETHUSDT", "DOGEUSDT", "LINKUSDT", "BATUSDT",
           "ATOMUSDT", "IOSTUSDT", "KAVAUSDT", "ZILUSDT"]
DATES = ["2026-11-03"]
HORIZON_S = 10


def main() -> int:
    print(__doc__.split("PRE-REGISTERED DECISION RULE")[1].split("-----\n")[1].strip())
    print("\n" + "=" * 86 + "\n")
    print(f"maker fee {micro.MAKER_FEE_BP:.1f}bp per fill (Binance USD-M, VIP 0), "
          f"{HORIZON_S}s mark-out horizon\n")

    structure, economics = [], []
    for sym in SYMBOLS:
        for date in DATES:
            df = micro.fetch_day(sym, date)
            if df is None or df.empty:
                print(f"  {sym} {date}: not in archive, skipped")
                continue
            d = micro.summarise(sym, date, df)
            structure.append(d.__dict__)
            dec = micro.decompose(df, horizon_s=HORIZON_S)
            buckets = micro.by_size(dec)
            economics.append({
                "symbol": sym, "date": date,
                "net_avg": dec["real"].mean() - micro.MAKER_FEE_BP,
                "net_small": buckets["net"].iloc[0],
                "net_large": buckets["net"].iloc[-1],
                "adv_small": buckets["adv"].iloc[0],
                "adv_large": buckets["adv"].iloc[-1],
            })

    s = pd.DataFrame(structure)
    print("=== book structure: is the spread competitive, or just the tick? ===\n")
    print(f"{'symbol':>9s} {'trades':>9s} {'$ notional':>12s} {'tick bp':>8s} "
          f"{'spread':>8s} {'1-tick':>7s}")
    print("-" * 60)
    for _, r in s.iterrows():
        print(f"{r['symbol']:>9s} {int(r['trades']):>9,d} {r['notional_usd']/1e6:>11,.1f}m "
              f"{r['tick_bp']:>8.2f} {r['spread_ticks']:>6.1f}tk "
              f"{r['share_one_tick']*100:>6.1f}%")

    e = pd.DataFrame(economics)
    print("\n=== per-fill economics, bp (positive = the maker keeps it) ===\n")
    print(f"{'symbol':>9s} {'net avg':>9s} {'net small':>10s} {'net large':>10s} "
          f"{'adv small':>10s} {'adv large':>10s}   verdict")
    print("-" * 78)
    for _, r in e.iterrows():
        c1 = r["net_avg"] > 0
        c2 = r["net_large"] > 0
        v = "PROCEED" if (c1 and c2) else ("front-of-queue only" if c1 else "no")
        print(f"{r['symbol']:>9s} {r['net_avg']:>9.3f} {r['net_small']:>10.3f} "
              f"{r['net_large']:>10.3f} {r['adv_small']:>10.3f} "
              f"{r['adv_large']:>10.3f}   {v}")

    c1 = e["net_avg"] > 0
    c2 = e["net_large"] > 0
    print(f"\ncriterion 1 (net > 0 on average): {int(c1.sum())} of {len(e)} symbols")
    print(f"criterion 2 (net > 0 for the largest prints): {int(c2.sum())} of {len(e)} symbols")
    if (c1 & c2).any():
        print("\nPROCEED: " + ", ".join(e.loc[c1 & c2, "symbol"]))
    else:
        print("\nSTOP. Where the spread is competitive it is already below adverse")
        print("selection; where it is wide it is wide because of the tick floor, and")
        print("the edge in it belongs to whoever is at the front of the queue.")
        print("That is a latency rent. Nothing here can buy it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
