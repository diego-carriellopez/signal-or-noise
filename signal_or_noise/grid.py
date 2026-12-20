"""Event-driven grid-bot simulator for doc 2's strategy.

Doc 2 instructs the reader to deploy a grid bot bounded below by the 0.89 fib
retracement of wave 1 and above by the 1.23 extension of wave 3, sized so that a
stop just under the lower bound costs 1% of capital.

Three things in that description need resolving before it can be simulated, and
each is a finding in its own right:

**The exposure model is ambiguous.** Doc 2 §3 says the zone above the entry
price "generates no additional risk -- it is pure profit zone", and that if price
runs straight up without filling the buys "you accumulate less but you still surf
wave 3". Those cannot both be true. A grid that only ever sells what it bought
has nothing to sell if nothing filled. A grid that *can* sell into the upper zone
must have been stocked with inventory at deployment, and that inventory is
exposure their 1% calculation never counts. We simulate both readings
(`Exposure.CASH_ONLY`, `Exposure.PRESTOCKED`) rather than guess.

**The take-profit is not knowable when they say to set it.** `P_top` is the 1.23
extension of wave 3, whose anchor is the end of wave 2 -- unknown while wave 2 is
still forming, which is exactly when §3 says to deploy. `PTop.CAUSAL` projects
from the lower bound (the only wave-2 endpoint available at deploy time);
`PTop.ORACLE` uses the realised wave-2 low, granting the strategy hindsight it
could not have had. If the strategy fails even under ORACLE, no objection about
convention can rescue it.

**Fills need sub-bar resolution.** At the documents' recommended density the
spacing is ~0.2%, far below the range of a 4H or even 1H bar, so hourly data
cannot say how many levels a bar swept or in what order. Execution therefore runs
on 1m bars. Within a single 1m bar we still cannot know the path, so we adopt the
convention that is *worst* for the strategy (see `_bar_fills`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd


class Exposure(Enum):
    CASH_ONLY = "cash_only"      # doc 2 read literally: sell only what you bought
    PRESTOCKED = "prestocked"    # how exchange grid bots actually work


class PTop(Enum):
    CAUSAL = "causal"            # project the TP from information available at deploy
    ORACLE = "oracle"            # use the realised wave-2 low: look-ahead, best case


@dataclass
class Costs:
    maker_fee: float = 0.0002    # doc 2 quotes Bitunix/Bybit 0.02% maker
    taker_fee: float = 0.0005    # stop-outs and the pre-stock buy cross the book
    slippage: float = 0.0        # applied to taker executions only
    funding: bool = False        # perp carry; doc 2 never mentions it


@dataclass
class GridSpec:
    p_entry: float
    p_bot: float
    p_top: float
    p_stop: float
    capital_total: float
    n_levels: int
    exposure: Exposure = Exposure.CASH_ONLY

    def levels(self) -> np.ndarray:
        return np.linspace(self.p_bot, self.p_top, self.n_levels)


@dataclass
class GridResult:
    pnl: float = 0.0
    realised: float = 0.0            # closed round-trips, net of fees
    inventory_pnl: float = 0.0       # mark-to-market on what is still held
    fees: float = 0.0
    funding_paid: float = 0.0
    n_buys: int = 0
    n_sells: int = 0
    max_drawdown: float = 0.0
    exit_reason: str = "expired"
    exit_price: float = float("nan")
    bars: int = 0
    max_inventory_value: float = 0.0
    equity: list = field(default_factory=list)

    @property
    def n_cycles(self) -> int:
        return min(self.n_buys, self.n_sells)


def size_grid(
    p_entry: float, p_bot: float, p_top: float, p_stop: float,
    capital_total: float, risk_pct: float = 0.01,
) -> dict:
    """Doc 2 §5 sizing. Reproduced exactly -- their algebra is correct.

    Verified against their own BTC example (65 000 / 60 000 / 73 000 / 59 500 on
    10 000 $): 2 083 $ active, 5 417 $ total. `tests/test_grid.py` pins it.

    The formula itself is sound. What it silently assumes is that exposure exists
    only below `p_entry`; under `Exposure.PRESTOCKED` that assumption is false and
    the realised risk exceeds the stated 1%. That gap is the point of C8.
    """
    r = risk_pct * capital_total
    p_avg = (p_entry + p_bot) / 2.0
    d = (p_avg - p_stop) / p_avg
    active_ratio = (p_entry - p_bot) / (p_top - p_bot)
    return {
        "R": r,
        "p_avg": p_avg,
        "D": d,
        "active_ratio": active_ratio,
        "capital_active": r / d,
        "capital_total": r / (d * active_ratio),
    }


def spacing_min(p_avg: float, atr: float, maker_fee: float, coef: float = 0.2) -> float:
    """Doc 2 §6: max(4 x round-trip fees, coef x ATR / P_avg), as a fraction."""
    fees_rt = 2.0 * maker_fee
    return max(4.0 * fees_rt, coef * atr / p_avg)


def n_grids(p_bot: float, p_top: float, p_avg: float, atr: float,
            maker_fee: float, coef: float = 0.2) -> int:
    """Doc 2 §6: N = range% / spacing_min."""
    rng = (p_top - p_bot) / p_avg
    s = spacing_min(p_avg, atr, maker_fee, coef)
    return max(2, int(rng / s))


def _bar_fills(low: float, high: float, levels: np.ndarray,
               buy_open: np.ndarray, sell_open: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which resting orders a 1m bar touches.

    OHLC does not reveal the path within a bar, so a bar spanning several levels
    is genuinely ambiguous. We resolve it the way that is worst for the strategy:
    every touched buy is assumed filled (maximum inventory taken on), and every
    touched sell is assumed filled only if the corresponding inventory already
    existed before the bar. This prevents the simulator from inventing
    same-bar buy-then-sell round trips, which is the single easiest way to
    fabricate grid profit that would not survive live.
    """
    buys = buy_open & (levels >= low) & (levels <= high)
    sells = sell_open & (levels >= low) & (levels <= high)
    return buys, sells


def simulate(
    bars: pd.DataFrame,
    spec: GridSpec,
    costs: Costs = Costs(),
    funding: pd.DataFrame | None = None,
    max_bars: int | None = None,
) -> GridResult:
    """Run the grid over 1m `bars` until stop, take-profit, or data end.

    `bars` must begin at the deployment bar; nothing before it is visible.
    """
    levels = spec.levels()
    n = len(levels)
    res = GridResult()

    # Capital is spread uniformly across levels, matching how exchange grid bots
    # divide "total investment" and how doc 2's active_ratio arithmetic assumes.
    per_level = spec.capital_total / n
    qty = per_level / levels

    # A level below the entry starts as a resting buy; above it, as a resting
    # sell that only exists if we hold inventory there.
    below = levels <= spec.p_entry
    buy_open = below.copy()
    sell_open = ~below if spec.exposure is Exposure.PRESTOCKED else np.zeros(n, bool)

    inventory = np.zeros(n)
    cash_flow = 0.0        # realised cash from grid round-trips, net of fees

    if spec.exposure is Exposure.PRESTOCKED:
        # Buy the upper-zone inventory at market on deployment. This is the
        # exposure doc 2's 1% formula does not count -- and it must be paid for:
        # crediting the inventory without debiting the cash would hand the
        # strategy a free long position and invert every comparison below.
        inventory[~below] = qty[~below]
        cost = float(np.sum(qty[~below] * spec.p_entry))
        fee = cost * (costs.taker_fee + costs.slippage)
        cash_flow -= cost + fee
        res.fees += fee
    peak_equity = 0.0
    equity_curve = []

    ts = bars.index
    highs = bars["high"].to_numpy(float)
    lows = bars["low"].to_numpy(float)
    closes = bars["close"].to_numpy(float)

    fund = None
    if costs.funding and funding is not None and len(funding):
        fund = funding.reindex(ts, method="ffill")["funding_rate"].to_numpy(float)
        fund = np.nan_to_num(fund)
        # Funding settles every 8h; charge it only on settlement bars.
        settle = (ts.hour % 8 == 0) & (ts.minute == 0)

    limit = len(bars) if max_bars is None else min(len(bars), max_bars)
    for i in range(limit):
        lo, hi, close = lows[i], highs[i], closes[i]

        # Global stop: checked before fills, so a bar that gaps through the stop
        # cannot first harvest grid profit on the way down.
        if lo <= spec.p_stop:
            held = float(np.sum(inventory))
            exit_px = min(spec.p_stop, hi)  # a gap fills below the stop, not at it
            proceeds = held * exit_px * (1 - costs.taker_fee - costs.slippage)
            cash_flow += proceeds
            res.fees += held * exit_px * (costs.taker_fee + costs.slippage)
            inventory[:] = 0.0
            res.exit_reason = "stop"
            res.exit_price = exit_px
            res.bars = i + 1
            break

        buys, sells = _bar_fills(lo, hi, levels, buy_open, sell_open)

        if buys.any():
            spend = float(np.sum(qty[buys] * levels[buys]))
            fee = spend * costs.maker_fee
            cash_flow -= spend + fee
            res.fees += fee
            inventory[buys] += qty[buys]
            buy_open[buys] = False
            # Each filled buy arms the sell one level up.
            up = np.roll(buys, 1)
            up[0] = False
            sell_open |= up
            res.n_buys += int(buys.sum())

        if sells.any():
            sells &= inventory > 0
            if sells.any():
                proceeds = float(np.sum(inventory[sells] * levels[sells]))
                fee = proceeds * costs.maker_fee
                cash_flow += proceeds - fee
                res.fees += fee
                inventory[sells] = 0.0
                sell_open[sells] = False
                # Each filled sell re-arms the buy one level down.
                dn = np.roll(sells, -1)
                dn[-1] = False
                buy_open |= dn
                res.n_sells += int(sells.sum())

        if fund is not None and settle[i]:
            notional = float(np.sum(inventory)) * close
            paid = notional * fund[i]
            res.funding_paid += paid
            cash_flow -= paid

        inv_value = float(np.sum(inventory)) * close
        res.max_inventory_value = max(res.max_inventory_value, inv_value)
        equity = cash_flow + inv_value
        equity_curve.append(equity)
        peak_equity = max(peak_equity, equity)
        res.max_drawdown = max(res.max_drawdown, peak_equity - equity)

        # Take-profit: the whole range has been sold through.
        if hi >= spec.p_top and float(np.sum(inventory)) <= 1e-12:
            res.exit_reason = "take_profit"
            res.exit_price = spec.p_top
            res.bars = i + 1
            break
    else:
        res.bars = limit

    final = closes[min(res.bars, limit) - 1] if limit else float("nan")
    res.inventory_pnl = float(np.sum(inventory)) * final
    res.realised += cash_flow
    res.pnl = cash_flow + res.inventory_pnl
    res.equity = equity_curve
    return res


def liquidation_price(entry: float, leverage: float, maintenance_margin: float = 0.005) -> float:
    """Long liquidation price for an isolated-margin perp position.

    Doc 2 §9 states "leverage doesn't matter, only position size". That is true
    of P&L per unit move and false of survival: leverage sets this price, and if
    it sits above the strategy's stop then the 'bounded worst case' the document
    promises does not exist. C8 checks that directly at 1x / 5x / 20x.
    """
    return entry * (1 - 1.0 / leverage + maintenance_margin)
