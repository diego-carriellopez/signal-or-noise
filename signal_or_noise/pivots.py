"""Percentage ZigZag pivot detection, with explicit knowability timestamps.

This module exists to make the rest of the study honest.

A ZigZag pivot marks an extreme that can only be *recognised* later, once price
has retraced `pct` away from it. Backtests that place a trade "at the start of
wave 2" using a pivot located at its extreme bar are trading on information that
did not exist yet, and that single mistake is enough to manufacture an edge out
of noise. It is the most common defect in retail Elliott backtests.

So every pivot here carries two indices:

    bar_idx      the bar holding the extreme price (drawn on the chart)
    knowable_at  the first bar at which the detector could confirm it (tradable)

Nothing downstream may use `bar_idx` for entry timing, sizing, or level
construction. `tests/test_causality.py` enforces this at the detector level by
replaying the series bar by bar and asserting the streaming and batch detectors
agree exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

HIGH, LOW = 1, -1


@dataclass(frozen=True)
class Pivot:
    bar_idx: int      # bar of the extreme itself
    knowable_at: int  # bar at which confirmation became available
    price: float
    kind: int         # HIGH (+1) or LOW (-1)

    @property
    def lag(self) -> int:
        """Bars between the extreme and its confirmation. Never negative."""
        return self.knowable_at - self.bar_idx


def zigzag(high: np.ndarray, low: np.ndarray, pct: float) -> list[Pivot]:
    """Alternating high/low pivots confirmed by a `pct` fractional reversal.

    A tracked high is confirmed once some later bar's low falls `pct` below it;
    a tracked low is confirmed once some later bar's high rises `pct` above it.

    Intrabar ambiguity: when one bar both extends the running extreme and
    triggers the reversal threshold, we do not know which happened first from
    OHLC alone. We give priority to extending the extreme, the conventional
    ZigZag choice. Either branch is causal, so `knowable_at` stays valid.

    Both ends of the window are trimmed, for opposite reasons:

    - The final, still-unconfirmed extreme is not emitted. At the right edge it
      has no confirmation bar, and returning it would smuggle in exactly the
      look-ahead this module exists to prevent.
    - A leading pivot sitting on bar 0 is dropped. If the series happens to open
      mid-leg, bar 0 is trivially the running extreme and gets "confirmed" as
      soon as price moves `pct` the other way -- but its extremity is an artifact
      of where we started loading data, not of market structure. Letting it
      through would seed wave counts with a fake swing whose price depends on the
      backtest's start date.
    """
    n = len(high)
    if n == 0:
        return []
    if not 0 < pct < 1:
        raise ValueError(f"pct must be a fraction in (0, 1), got {pct}")

    out: list[Pivot] = []
    # Seed direction on whichever threshold the series crosses first, so the
    # result does not depend on an arbitrary initial guess.
    direction = 0
    ext_price, ext_idx = high[0], 0
    lo_price, lo_idx = low[0], 0

    for i in range(1, n):
        if direction == 0:
            if high[i] > ext_price:
                ext_price, ext_idx = high[i], i
            if low[i] < lo_price:
                lo_price, lo_idx = low[i], i
            if low[i] <= ext_price * (1 - pct):
                out.append(Pivot(ext_idx, i, float(ext_price), HIGH))
                direction, ext_price, ext_idx = LOW, low[i], i
            elif high[i] >= lo_price * (1 + pct):
                out.append(Pivot(lo_idx, i, float(lo_price), LOW))
                direction, ext_price, ext_idx = HIGH, high[i], i
        elif direction == HIGH:
            if high[i] > ext_price:
                ext_price, ext_idx = high[i], i
            elif low[i] <= ext_price * (1 - pct):
                out.append(Pivot(ext_idx, i, float(ext_price), HIGH))
                direction, ext_price, ext_idx = LOW, low[i], i
        else:
            if low[i] < ext_price:
                ext_price, ext_idx = low[i], i
            elif high[i] >= ext_price * (1 + pct):
                out.append(Pivot(ext_idx, i, float(ext_price), LOW))
                direction, ext_price, ext_idx = HIGH, high[i], i

    if out and out[0].bar_idx == 0:
        del out[0]
    return out


def zigzag_df(df: pd.DataFrame, pct: float) -> pd.DataFrame:
    """`zigzag` over an OHLC frame, returned as a table with timestamps."""
    pv = zigzag(df["high"].to_numpy(), df["low"].to_numpy(), pct)
    if not pv:
        return pd.DataFrame(
            columns=["bar_idx", "knowable_at", "price", "kind", "ts", "knowable_ts", "lag"]
        )
    out = pd.DataFrame(
        {
            "bar_idx": [p.bar_idx for p in pv],
            "knowable_at": [p.knowable_at for p in pv],
            "price": [p.price for p in pv],
            "kind": [p.kind for p in pv],
        }
    )
    out["ts"] = df.index[out["bar_idx"]]
    out["knowable_ts"] = df.index[out["knowable_at"]]
    out["lag"] = out["knowable_at"] - out["bar_idx"]
    return out


def confirmed_by(pivots: list[Pivot], bar: int) -> list[Pivot]:
    """The pivots a real-time observer would hold at `bar`. The causal view."""
    return [p for p in pivots if p.knowable_at <= bar]


def alternating(pivots: list[Pivot]) -> bool:
    """Invariant: pivot kinds strictly alternate and indices strictly advance."""
    for a, b in zip(pivots, pivots[1:]):
        if a.kind == b.kind or b.bar_idx <= a.bar_idx or b.knowable_at <= a.knowable_at:
            return False
    return all(p.knowable_at >= p.bar_idx for p in pivots)
