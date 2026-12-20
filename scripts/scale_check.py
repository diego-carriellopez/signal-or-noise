"""What capital changes, and what it cannot buy.

Sections 11, 12 and 13 all reached STOP or FAIL at retail scale. This asks
which of those verdicts are about the strategies and which are about the
account, by computing break-evens rather than assuming a fee tier or a
financing spread -- both of which are negotiated, not published.

Three findings, in increasing order of importance:

1. Market making flips on the fee tier alone. At the retail 2.0bp maker fee
   no symbol is viable from the back of the queue. At zero, two are. With a
   0.5bp rebate, four are -- and seven from the front of the queue, which is
   what colocation buys.

2. Levered risk parity does NOT flip, and section 11 overstated why. Sharpe is
   invariant to leverage before financing, so the CEILING of a levered sleeve
   is its unlevered Sharpe. Ours is 0.667 against 60/40's 0.771, so no
   borrowing rate -- not even zero -- lifts it above the benchmark. Cheap
   financing is necessary and not sufficient.

3. The thing capital cannot buy is history, and the thing it does not need to
   buy is breadth. A prediction strategy at Sharpe 0.38 needs 26.7 years to
   confirm. Liquidity provision on one mid-cap perpetual prints thousands of
   fills a day, so the same statistical confidence arrives in hours. That gap
   -- not the size of the edge -- is the real difference between the two.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signal_or_noise import construct, tradfi

TD = 252.0

# Realized half-spreads from FINDINGS section 12 (net + the 2.0bp maker fee),
# front-of-queue (smallest prints) and back-of-queue (largest prints).
REALIZED = {
    "BTCUSDT": (-0.678, -0.507), "ETHUSDT": (-0.560, -0.554),
    "DOGEUSDT": (0.694, -0.432), "LINKUSDT": (0.214, -0.871),
    "BATUSDT": (0.650, -0.980), "ATOMUSDT": (3.606, 1.845),
    "IOSTUSDT": (1.195, -0.649), "KAVAUSDT": (0.749, -0.118),
    "ZILUSDT": (2.284, 0.707),
}

# WITHDRAWN -- see FINDINGS section 15. Section 2 of this script is kept only so
# the error stays legible; its numbers should not be quoted.
#
#   MEAN_BP is an EQUAL-WEIGHTED mean over prints whose median size is $9.47.
#   Dollar-weighted -- which is what a P&L is -- the same bucket is NEGATIVE
#   (-2.917bp on this day, and 0 of 22 days positive). So "fills to t=1.96"
#   measures how long it takes to confirm a number with the wrong sign.
#
#   VARIANCE_INFLATION was hard-coded and is not reproducible from the lags
#   named in the comment that used to sit here, which give 2.03. Measured
#   properly it is ~4.8-5.0 within-day and ~55x between-day.
FILLS_PER_DAY = 8470
MEAN_BP = 1.842          # equal-weighted; dollar-weighted is -2.917
STD_BP = 5.868
VARIANCE_INFLATION = 4.9  # within-day; between-day is ~55x


def fills_to_significance(net_bp: float, std_bp: float = STD_BP,
                          inflation: float = VARIANCE_INFLATION) -> float:
    """Fills needed for t = 1.96, correcting for correlation between fills."""
    if net_bp <= 0:
        return float("inf")
    return (1.96 * std_bp / net_bp) ** 2 * inflation


def main() -> int:
    print(__doc__.strip())
    print("\n" + "=" * 78 + "\n")

    print("1. MARKET MAKING -- break-even maker fee by symbol\n")
    print(f"{'symbol':>9s} {'front-of-queue':>15s} {'back-of-queue':>14s}  "
          f"{'2.0bp':>6s} {'0.0bp':>6s} {'-0.5bp':>7s}")
    print("-" * 62)
    for sym, (front, back) in REALIZED.items():
        marks = "".join(f"{'  yes' if back - f > 0 else '   no':>7s}"
                        for f in (2.0, 0.0, -0.5))
        print(f"{sym:>9s} {front:>14.3f}bp {back:>13.3f}bp {marks}")
    for fee in (2.0, 0.0, -0.5):
        nb = sum(1 for _, b in REALIZED.values() if b - fee > 0)
        nf = sum(1 for f, _ in REALIZED.values() if f - fee > 0)
        print(f"  maker fee {fee:>5.1f}bp -> {nb}/9 viable from the back of the "
              f"queue, {nf}/9 from the front")

    print("\n2. HOW FAST YOU WOULD KNOW\n")
    print(f"  ATOMUSDT, back-of-queue: {FILLS_PER_DAY:,} fills/day, "
          f"mean {MEAN_BP:+.3f}bp, std {STD_BP:.3f}bp")
    print(f"  fills are correlated through inventory: variance inflation "
          f"{VARIANCE_INFLATION:.2f}x\n")
    print(f"{'maker fee':>11s} {'net/fill':>10s} {'fills to t=1.96':>16s} "
          f"{'at 1,000 fills/day':>19s}")
    print("-" * 60)
    for fee in (2.0, 0.5, 0.0, -0.5):
        net = MEAN_BP - fee
        need = fills_to_significance(net)
        if not np.isfinite(need):
            print(f"{fee:>10.1f}bp {net:>9.3f}bp {'never':>16s} {'never':>19s}")
        else:
            print(f"{fee:>10.1f}bp {net:>9.3f}bp {need:>16,.0f} "
                  f"{need/1000:>16,.1f} days")
    print("\n  WITHDRAWN -- see FINDINGS section 15. The +1.842bp above is "
          "equal-weighted over")
    print("  prints whose median size is $9.47. Dollar-weighted the same bucket is")
    print("  -2.917bp, and negative on 22 of 22 days. For comparison, corrected:")
    print("  60/40 needs 6.9 years and clears t=3.40 on the sample we have.")

    print("\n3. LEVERED RISK PARITY -- what borrowing rate would be enough?\n")
    closes = tradfi.closes(tradfi.load_panel())[
        ["SPY", "IEF", "LQD", "DBC", "VNQ"]].dropna()
    r = closes.pct_change()
    ones = pd.Series(1.0, index=closes.columns)
    marks = pd.Series(r.index, index=r.index).resample("ME").last().dropna()
    rows = {}
    for d in marks:
        h = r.loc[:d].tail(252)
        if len(h) >= 120:
            rows[d] = construct.inverse_vol(
                ones, construct.shrunk_covariance(h)).abs()
    W = pd.DataFrame(rows).T.sort_index().reindex(r.index).ffill()
    base = ((W.shift(1) * r).sum(axis=1)
            - W.diff().abs().sum(axis=1).fillna(0) * 0.0007).dropna()
    bal = (0.6 * r["SPY"] + 0.4 * r["IEF"]).dropna()
    bench = (bal.mean() * TD) / (bal.std() * np.sqrt(TD))
    unlev = (base.mean() * TD) / (base.std() * np.sqrt(TD))
    print(f"  60/40 Sharpe {bench:.3f}   unlevered inverse-vol Sharpe {unlev:.3f}\n")
    print(f"{'borrow rate':>12s} {'2.6x net ann':>14s} {'Sharpe':>8s}   available to")
    print("-" * 64)
    for rate, who in ((0.053, "retail margin"), (0.048, "prime broker"),
                      (0.045, "futures-implied"), (0.000, "nobody (free money)")):
        x = (base * 2.6 - 1.6 * rate / TD).dropna()
        ann, vol = x.mean() * TD, x.std() * np.sqrt(TD)
        print(f"{rate*100:>11.1f}% {ann*100:>13.2f}% {ann/vol:>8.3f}   {who}")
    print(f"\n  Even at zero cost the Sharpe cannot exceed the unlevered {unlev:.3f},")
    print(f"  which is already below 60/40's {bench:.3f}. Capital does not fix this.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
