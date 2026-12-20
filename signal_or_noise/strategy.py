"""Construct doc 2's grid setups from wave counts, and the controls that judge them.

Deployment timing follows doc 2 §3: wave 1 is complete, wave 2 has begun to
correct it, and the bot goes live now. Causally that means the moment a ZigZag
HIGH is *confirmed* -- which is itself the evidence that a retracement is under
way. So a setup is emitted at `pivot.knowable_at`, never at the bar of the high
itself, and `p_entry` is the close on that bar rather than the high's price.
That gap is not cosmetic: on 4H BTC the median confirmation lag runs from one bar
at a 3% threshold to nine bars at 12%.

The controls matter more than the strategy. Doc 2 §2 asserts that a grid without
Elliott-derived Fibonacci bounds "is just a casino". `random_setups` builds grids
with the same width, the same duration and the same sizing at randomly chosen
times. If the Elliott-derived bounds cannot beat those, the wave analysis is
contributing nothing and no amount of detail elsewhere rescues it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import fib
from .grid import Exposure, GridSpec, PTop, n_grids, size_grid
from .pivots import HIGH, LOW, Pivot

# Doc 2's BTC example puts the stop 500 below a 60 000 lower bound.
STOP_BUFFER = (60_000 - 59_500) / 60_000
W2_INVALIDATION = 0.89   # doc 2 §3: beyond the 0.89 fib of W1 the count is void
W3_TARGET = 1.23         # doc 2 §3: the take-profit


@dataclass
class Setup:
    deploy_idx: int          # bar at which the grid goes live (knowable_at)
    p_entry: float
    p_bot: float
    p_top: float
    p_stop: float
    w1_low: float
    w1_high: float
    rr: float
    ptop_mode: str
    label: str = "elliott"

    @property
    def valid(self) -> bool:
        return (
            np.isfinite([self.p_entry, self.p_bot, self.p_top, self.p_stop]).all()
            and self.p_bot < self.p_entry < self.p_top
            and self.p_stop < self.p_bot
        )


def _rr(p_entry: float, p_top: float, p_stop: float) -> float:
    risk = p_entry - p_stop
    return (p_top - p_entry) / risk if risk > 0 else float("nan")


def elliott_setups(
    bars: pd.DataFrame,
    pivots: list[Pivot],
    ptop: PTop = PTop.CAUSAL,
) -> list[Setup]:
    """One setup per confirmed up-leg, deployed at the bar of confirmation.

    `PTop.ORACLE` anchors the 1.23 projection on the wave-2 low that actually
    materialised -- information unavailable at deployment. It exists so the
    strategy can be evaluated under hindsight it could never have had: if it
    fails even then, the failure is not a matter of choosing the wrong anchor.
    """
    closes = bars["close"].to_numpy(float)
    out: list[Setup] = []

    for k in range(1, len(pivots)):
        lo, hi = pivots[k - 1], pivots[k]
        if not (lo.kind == LOW and hi.kind == HIGH and hi.price > lo.price):
            continue

        deploy = hi.knowable_at
        if deploy >= len(closes):
            continue

        p_entry = float(closes[deploy])
        p_bot = fib.project_retracement(lo.price, hi.price, W2_INVALIDATION)
        p_stop = p_bot * (1 - STOP_BUFFER)

        if ptop is PTop.CAUSAL:
            # The only wave-2 endpoint knowable at deploy time is the level at
            # which the count would be invalidated, so project from there.
            anchor = p_bot
        else:
            nxt = pivots[k + 1] if k + 1 < len(pivots) else None
            if nxt is None or nxt.kind != LOW:
                continue
            anchor = nxt.price
        p_top = fib.project_extension(lo.price, hi.price, anchor, W3_TARGET)

        s = Setup(deploy, p_entry, p_bot, p_top, p_stop, lo.price, hi.price,
                  _rr(p_entry, p_top, p_stop), ptop.value)
        if s.valid:
            out.append(s)
    return out


def random_setups(
    bars: pd.DataFrame,
    reference: list[Setup],
    seed: int = 0,
) -> list[Setup]:
    """Width- and duration-matched grids at random times -- the casino control.

    Each reference setup is reproduced with its geometry preserved in *relative*
    terms (same fractional distances from entry to each bound) but anchored at a
    randomly chosen bar. Any edge that survives here comes from grid mechanics
    and market conditions, not from Elliott.
    """
    rng = np.random.default_rng(seed)
    closes = bars["close"].to_numpy(float)
    n = len(closes)
    out: list[Setup] = []
    for s in reference:
        idx = int(rng.integers(0, n - 1))
        p_entry = float(closes[idx])
        scale = p_entry / s.p_entry
        out.append(
            Setup(idx, p_entry, s.p_bot * scale, s.p_top * scale, s.p_stop * scale,
                  s.w1_low * scale, s.w1_high * scale,
                  _rr(p_entry, s.p_top * scale, s.p_stop * scale),
                  s.ptop_mode, label="random")
        )
    return out


def build_spec(
    setup: Setup,
    capital: float,
    atr: float,
    maker_fee: float,
    coef: float = 0.2,
    risk_pct: float = 0.01,
    exposure: Exposure = Exposure.CASH_ONLY,
    n_override: int | None = None,
) -> tuple[GridSpec, dict]:
    """Apply doc 2's §5 sizing and §6 grid-count rules to a setup."""
    sizing = size_grid(setup.p_entry, setup.p_bot, setup.p_top, setup.p_stop,
                       capital, risk_pct)
    n = n_override or n_grids(setup.p_bot, setup.p_top, sizing["p_avg"],
                              atr, maker_fee, coef)
    spec = GridSpec(
        p_entry=setup.p_entry, p_bot=setup.p_bot, p_top=setup.p_top,
        p_stop=setup.p_stop, capital_total=sizing["capital_total"],
        n_levels=int(n), exposure=exposure,
    )
    return spec, sizing


def atr(bars: pd.DataFrame, period: int = 14) -> float:
    """Wilder ATR over the trailing window. Doc 2 §7 uses ATR(14) on 1H or 4H."""
    h, l, c = bars["high"], bars["low"], bars["close"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    v = tr.rolling(period).mean().iloc[-1]
    return float(v) if np.isfinite(v) else float(tr.mean())


def buy_and_hold(bars: pd.DataFrame, capital: float) -> float:
    """P&L of holding `capital` of the asset across the same window."""
    if len(bars) < 2:
        return 0.0
    c = bars["close"].to_numpy(float)
    return capital * (c[-1] / c[0] - 1.0)


def single_entry(bars: pd.DataFrame, setup: Setup, capital: float,
                 fee: float, entry_ratio: float = 0.618) -> tuple[float, str]:
    """One limit order at the 0.618 retracement, same stop and target.

    The honest benchmark for the grid: if laddering thirty orders does not beat a
    single resting bid with identical risk, the laddering is just paying fees.
    """
    level = fib.project_retracement(setup.w1_low, setup.w1_high, entry_ratio)
    h, l = bars["high"].to_numpy(float), bars["low"].to_numpy(float)
    qty = capital / level
    filled = False
    for i in range(len(bars)):
        if not filled and l[i] <= level:
            filled = True
            continue
        if filled:
            if l[i] <= setup.p_stop:
                return qty * (setup.p_stop - level) - qty * level * fee * 2, "stop"
            if h[i] >= setup.p_top:
                return qty * (setup.p_top - level) - qty * level * fee * 2, "take_profit"
    if not filled:
        return 0.0, "never_filled"
    return qty * (bars["close"].to_numpy(float)[-1] - level) - qty * level * fee * 2, "expired"
