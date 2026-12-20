"""Panel backtest engine: signals in, net-of-cost return stream out.

One rule governs correctness here: **the engine applies the lag, signals never
do.** A signal computed from data through `t` is shifted once and multiplied by
the return from `t` to `t+1`. If a signal also shifted itself the effect would be
lagged twice and quietly destroyed; if neither shifted, the backtest would trade
on the return it is predicting. Both mistakes are invisible in the output, which
is why `tests/test_portfolio.py` checks the lag against a constructed oracle
signal that can only make money with look-ahead.

Costs charged, in the order they occur:

    trading     taker fee + slippage on |change in position|, since a rebalance
                crosses the book
    funding     perpetual carry on the position actually held, accrued at each
                8h settlement. A long paying positive funding loses money.
    borrow      nothing extra: on a perp the short leg's cost *is* funding, so
                charging a separate borrow fee would double-count it.

The documents that started this project omit funding entirely. On a held perp it
is usually the largest recurring drag, so omitting it does not make a backtest
slightly optimistic -- it removes the dominant cost of the position.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ANNUAL_DAYS = 365.0
FUNDING_PER_DAY = 3  # Binance settles every 8h


@dataclass
class Costs:
    taker_fee: float = 0.0005     # 0.05% Binance USD-M taker
    slippage: float = 0.0002      # conservative for top-25 liquidity
    apply_funding: bool = True


@dataclass
class BacktestResult:
    returns: pd.Series
    equity: pd.Series
    gross_returns: pd.Series
    trading_cost: pd.Series
    funding_cost: pd.Series
    turnover: pd.Series
    positions: pd.DataFrame
    meta: dict = field(default_factory=dict)

    def sharpe(self, periods: float = ANNUAL_DAYS) -> float:
        r = self.returns.dropna()
        sd = r.std()
        return float(r.mean() / sd * np.sqrt(periods)) if sd > 0 else float("nan")

    def ann_return(self, periods: float = ANNUAL_DAYS) -> float:
        r = self.returns.dropna()
        return float(r.mean() * periods) if len(r) else float("nan")

    def ann_vol(self, periods: float = ANNUAL_DAYS) -> float:
        r = self.returns.dropna()
        return float(r.std() * np.sqrt(periods)) if len(r) else float("nan")

    def max_drawdown(self) -> float:
        eq = self.equity.dropna()
        if eq.empty:
            return float("nan")
        return float((eq / eq.cummax() - 1.0).min())

    def calmar(self) -> float:
        dd = abs(self.max_drawdown())
        return self.ann_return() / dd if dd > 0 else float("nan")

    def summary(self) -> dict:
        return {
            "ann_return": self.ann_return(),
            "ann_vol": self.ann_vol(),
            "sharpe": self.sharpe(),
            "max_dd": self.max_drawdown(),
            "calmar": self.calmar(),
            "turnover": float(self.turnover.mean()),
            "cost_drag": float(self.trading_cost.sum() + self.funding_cost.sum()),
            "n_obs": int(self.returns.notna().sum()),
        }


def metrics_from_returns(returns: pd.Series, periods: float = ANNUAL_DAYS) -> dict:
    """Score a bare return series the way BacktestResult scores its own.

    The audit stored its per-strategy return series (reports/strategies_returns.csv)
    but not the BacktestResult objects, so anything reading those rows back has to
    recompute. Deliberately mirrors the methods above rather than reimplementing
    them differently: a chart whose Sharpe disagrees with reports/strategies.csv
    would be worse than no chart. Verified equal to the stored columns.
    """
    r = pd.Series(returns).dropna()
    if r.empty:
        return {"ann_return": float("nan"), "ann_vol": float("nan"),
                "sharpe": float("nan"), "max_dd": float("nan"),
                "calmar": float("nan"), "n_obs": 0}
    sd = float(r.std())
    eq = (1.0 + r).cumprod()
    max_dd = float((eq / eq.cummax() - 1.0).min())
    ann_return = float(r.mean() * periods)
    return {
        "ann_return": ann_return,
        "ann_vol": float(sd * np.sqrt(periods)),
        "sharpe": float(r.mean() / sd * np.sqrt(periods)) if sd > 0 else float("nan"),
        "max_dd": max_dd,
        "calmar": ann_return / abs(max_dd) if max_dd < 0 else float("nan"),
        "n_obs": int(r.notna().sum()),
    }


def backtest(
    signal: pd.DataFrame,
    closes: pd.DataFrame,
    funding: pd.DataFrame | None = None,
    costs: Costs = Costs(),
    max_gross: float = 1.0,
) -> BacktestResult:
    """Run `signal` over `closes`, charging costs and funding.

    `signal` holds target weights as a fraction of equity, indexed like `closes`.
    Gross exposure is capped at `max_gross` so a leverage blow-up in one signal
    cannot masquerade as skill when compared against another.
    """
    closes = closes.sort_index()
    signal = signal.reindex_like(closes)

    rets = closes.pct_change(fill_method=None)

    # Cap gross exposure before lagging, so the cap is part of the decision the
    # strategy would actually have made at `t`.
    gross = signal.abs().sum(axis=1)
    scale = (max_gross / gross).clip(upper=1.0).replace([np.inf, -np.inf], 1.0).fillna(1.0)
    target = signal.mul(scale, axis=0).fillna(0.0)

    # The single lag. Positions decided at t are held across t -> t+1.
    held = target.shift(1).fillna(0.0)

    gross_ret = (held * rets).sum(axis=1, min_count=1)

    # `.fillna(0.0)` on the shifted frame, not on the difference: at inception the
    # prior position is flat, so building it is a real trade and must be charged.
    # Letting row 0 come out NaN and collapse to zero would hand every strategy a
    # free entry -- worth a full round-trip of fees on a high-turnover signal.
    turnover = (target - target.shift(1).fillna(0.0)).abs().sum(axis=1)
    trade_cost = turnover * (costs.taker_fee + costs.slippage)

    fund_cost = pd.Series(0.0, index=closes.index)
    if costs.apply_funding and funding is not None and not funding.empty:
        f = funding.reindex(closes.index).reindex(columns=closes.columns)
        # A long pays positive funding; a short receives it. Sign is the whole
        # ballgame for the carry strategy, and is pinned by a dedicated test.
        fund_cost = (held * f.fillna(0.0)).sum(axis=1, min_count=1).fillna(0.0)

    net = gross_ret.fillna(0.0) - trade_cost - fund_cost
    equity = (1.0 + net).cumprod()

    return BacktestResult(
        returns=net, equity=equity, gross_returns=gross_ret,
        trading_cost=trade_cost, funding_cost=fund_cost, turnover=turnover,
        positions=held,
        meta={"max_gross": max_gross, "taker_fee": costs.taker_fee,
              "slippage": costs.slippage, "funding": costs.apply_funding},
    )


def daily_funding(funding_8h: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Aggregate 8h funding settlements onto a daily index.

    Summing rather than averaging: three settlements a day each charge the
    position, so the daily cost is their sum. Averaging would understate the drag
    by a factor of three -- and it is precisely the drag that decides whether a
    carry strategy is real.
    """
    if funding_8h.empty:
        return pd.DataFrame(index=index)
    daily = funding_8h.resample("1D").sum()
    return daily.reindex(index).fillna(0.0)


def align_panel(
    bars: dict[str, pd.DataFrame],
    field: str = "close",
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Stack per-symbol frames into one aligned panel of a single field."""
    out = pd.DataFrame({s: d[field] for s, d in bars.items()}).sort_index()
    if start:
        out = out.loc[out.index >= pd.Timestamp(start, tz="UTC")]
    if end:
        out = out.loc[out.index < pd.Timestamp(end, tz="UTC")]
    return out


def mask_to_universe(signal: pd.DataFrame, membership: pd.DataFrame) -> pd.DataFrame:
    """Zero out positions in symbols outside the point-in-time universe.

    Without this a strategy can hold a coin during months when it was illiquid or
    not yet listed -- the most common source of impossible crypto backtest
    returns, since the biggest percentage moves happen exactly there.
    """
    return signal.where(membership.reindex_like(signal).fillna(False), 0.0)
