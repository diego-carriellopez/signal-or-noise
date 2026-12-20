"""Layer 5: what a trade actually costs, and how much the strategy can hold.

The problem with a flat slippage assumption
-------------------------------------------
paper.py charges a 5bp taker fee and 2bp of slippage per trade, independent of
order size. That is a reasonable guess for a $10,000 account and meaningless as
a description of execution: it says a $100 order and a $100,000,000 order move
the price by the same amount.

It also hides the question that decides whether any of this matters. FINDINGS.md
measured that fees took 48% of gross edge at $10k. The useful question is not
"is 2bp right" but "at what account size does this strategy stop working" --
because a strategy with a real edge and no capacity is a hobby, and one whose
capacity is large is a business. Flat costs cannot answer it; they make the
strategy look identical at every size.

Three components, each from published method rather than assumption
-------------------------------------------------------------------
1. FEE. Flat, and genuinely is flat: exchanges charge a rate, not a curve.

2. SPREAD, from the measured TICK SIZE. Not from Corwin & Schultz (2012),
   which is implemented here and FAILS validation on this data -- see below.
   The smallest observed non-zero price increment is the exchange tick, a hard
   floor on the spread; a liquid perpetual quotes one to two ticks wide. Median
   tick across this universe is 1.4bp of price, from 0.017bp on BTCUSDT to
   8.4bp on ATOMUSDT, which tracks liquidity as it should.

   WHY CORWIN-SCHULTZ WAS REJECTED. It returned a 34.6bp half-spread for
   BTCUSDT perpetuals, where the true spread is well under 1bp -- it is one of
   the most liquid instruments in existence. A spread is a property of the order
   book, so a correct estimator is invariant to how often you sample. This one
   is not: `frequency_invariance_check` gives 15.8bp at 4h bars, 42.5bp at
   daily and 124.3bp at weekly, scaling as the square root of the interval. It
   is measuring volatility. The estimator assumes high and low are transactions
   at the ask and bid and relies on non-trading periods to separate spread from
   variance; crypto trades continuously, and the spread here is roughly 1 part
   in 3,000 of the daily range, far below what the method can resolve. It was
   validated on equities and does not transfer. Kept in the module with this
   note so the next person does not reach for it again.

3. IMPACT, via the square-root law: impact = eta * sigma * sqrt(Q / ADV).
   Standard across Almgren et al. and the BARRA/Kyle literature: cost grows with
   the SQUARE ROOT of participation, not linearly. eta is the one free parameter
   and the literature puts it near 1; `impact_bps` takes it explicitly and
   scripts/capacity_test.py reports the answer across a range of it, because a
   capacity number quoted without that sensitivity is false precision.

What this module does NOT claim
--------------------------------
It is calibrated on daily bars from one venue's perpetual futures. The tick is
measured, but a one-tick half-spread is an assumption about how wide the book
quotes, not an observation of it, and illiquid names trade wider than that. The
capacity numbers are driven by IMPACT rather than spread -- at the sizes where
capacity binds, impact is an order of magnitude larger -- so that assumption
does not carry the conclusion. Treat capacity as an order of magnitude: the
difference between $100k and $100m is robust, the difference between $40m and
$60m is not.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ROOT2 = np.sqrt(2.0)
_K = 3.0 - 2.0 * ROOT2        # the Corwin-Schultz constant


@dataclass(frozen=True)
class CostModel:
    """Per-trade cost in fractional terms."""
    taker_fee: float = 0.0005      # exchange fee, flat
    eta: float = 1.0               # square-root impact coefficient
    participation_cap: float = 0.10  # max fraction of a day's volume to take
    min_half_spread: float = 0.00005  # floor: even a perfect book costs a tick

    def cost(self, notional: float, adv: float, sigma: float,
             half_spread: float) -> float:
        """Fractional cost of trading `notional` dollars.

        fee + half-spread + eta * sigma * sqrt(participation). The first two do
        not scale with size and the third does, which is the whole point.
        """
        if notional <= 0 or adv <= 0:
            return self.taker_fee + max(half_spread, self.min_half_spread)
        part = notional / adv
        impact = self.eta * sigma * np.sqrt(part)
        return self.taker_fee + max(half_spread, self.min_half_spread) + impact

    def capped_notional(self, notional: float, adv: float) -> float:
        """How much of `notional` can actually be executed in one day."""
        return min(notional, self.participation_cap * adv) if adv > 0 else 0.0


def corwin_schultz(high: pd.Series, low: pd.Series) -> pd.Series:
    """Daily bid-ask spread estimate from high/low prices, as a fraction.

    Returns the per-day series; callers normally take its mean. Days where the
    estimator goes negative are set to zero rather than dropped: dropping them
    selects the days where noise happened to push the estimate up, which biases
    the average spread upward.
    """
    h, l = high.astype(float), low.astype(float)
    ok = (h > 0) & (l > 0)
    hl = np.log(h.where(ok) / l.where(ok)) ** 2
    # beta: two consecutive single-day squared log ranges
    beta = hl + hl.shift(1)
    # gamma: the squared log range over the two days taken together
    h2 = pd.concat([h, h.shift(1)], axis=1).max(axis=1)
    l2 = pd.concat([l, l.shift(1)], axis=1).min(axis=1)
    gamma = np.log(h2 / l2) ** 2
    alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / _K - np.sqrt(gamma / _K)
    s = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    return s.clip(lower=0.0)


def frequency_invariance_check(df: pd.DataFrame) -> pd.DataFrame:
    """Does a spread estimator survive resampling? A real one must.

    The spread is a property of the order book, not of the observer's sampling
    rate. An estimator whose answer grows with the interval is reporting
    volatility. This is what disqualified Corwin-Schultz here.
    """
    rows = []
    for rule, label in (("4h", "4h"), ("1D", "1 day"), ("7D", "7 days")):
        d = df.resample(rule).agg({"high": "max", "low": "min", "close": "last"}).dropna()
        if len(d) < 30:
            continue
        s = corwin_schultz(d["high"], d["low"])
        rows.append({"interval": label, "n": len(d),
                     "cs_half_spread_bps": float(s.mean()) / 2 * 1e4,
                     "median_range_bps": float(np.log(d["high"] / d["low"]).median()) * 1e4})
    return pd.DataFrame(rows)


def tick_size(df: pd.DataFrame) -> float:
    """Smallest observed non-zero price increment: the exchange tick.

    A hard floor on the spread, and unlike Corwin-Schultz it is an observation
    rather than an inference. NaN when a symbol's price never moves, which in
    this panel means it stopped trading.
    """
    px = pd.concat([df["open"], df["high"], df["low"], df["close"]]).dropna().to_numpy()
    if px.size == 0:
        return float("nan")
    u = np.unique(np.round(px, 12))
    d = np.diff(u)
    d = d[d > 1e-12]
    return float(d.min()) if d.size else float("nan")


def calibrate(panel, lookback: int = 252, ticks_per_spread: float = 1.0) -> pd.DataFrame:
    """Per-symbol ADV, daily volatility and half-spread from the panel.

    One row per symbol, using the trailing `lookback` days. These come from the
    same bars the strategy trades on, not from a quoted schedule.

    `ticks_per_spread` is how many ticks wide the book is assumed to quote; the
    half-spread is half of that. 1.0 is deliberately conservative for a liquid
    perpetual, which typically quotes one tick wide, so the half-spread charged
    is roughly double the truth for the majors.
    """
    rows = []
    for sym in panel.symbols:
        df = panel.bars.get(sym)
        if df is None or len(df) < 30:
            continue
        tail = df.tail(lookback)
        ret = np.log(tail["close"]).diff()
        tick = tick_size(tail)
        price = float(tail["close"].iloc[-1])
        half = (ticks_per_spread * tick / price / 2.0) if (tick == tick and price > 0) else np.nan
        rows.append({
            "symbol": sym,
            "adv_usd": float(tail["quote_volume"].median()),
            "sigma_daily": float(ret.std()),
            "tick_bps": (tick / price * 1e4) if (tick == tick and price > 0) else np.nan,
            "half_spread": half,
            "days": len(tail),
        })
    return pd.DataFrame(rows).set_index("symbol").sort_values("adv_usd", ascending=False)
