"""Today's target book, sized by what the evidence actually supports.

This module is the reason the tool exists, and its shape is dictated by the audit
rather than by convention.

A normal trading dashboard puts a confident direction at the top and the risk
disclosure at the bottom. The measurements invert that ordering. Volatility
targeting is *robust* -- it halved maximum drawdown, and it is a deterministic
function of observable volatility, so it needs no statistical faith at all.
Funding is an *observable fact* at 8.69%/yr. But the momentum signal that decides
direction is **real but unproven**: Sharpe 0.756 against a 0.538 benchmark, yet
Hansen SPA p = 0.44 and a Deflated Sharpe of 0.74, which is to say we cannot rule
out luck.

So the direction arrives already shrunk. `EVIDENCE.conviction` converts the
strategy's own DSR into a size multiplier, applied to the whole book before it is
ever displayed. That is not a disclaimer bolted on afterwards; a user who wants
full size has to deliberately move a control away from what the evidence
supports, and the interface tells them what they are overriding.

Everything here calls the same functions the backtest called -- `signals.tsmom`,
`signals.vol_target`, `signals.realised_vol`. If the live book were computed by
separate code, its numbers would not be the numbers that were tested and the
whole evidence base would be void. `tests/test_book.py` pins that with a parity
test against the backtest.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from . import evaluate, grid, live, regime, signals, universe

# --- what the backtest actually measured, carried into the tool ---------------
# Source: reports/strategies.csv, S4_voltgt_S1_tsmom_30_vol over 45 perpetuals,
# 2020-01 to 2026-07, out-of-sample from 2023-07. 42 variants were tried.


@dataclass(frozen=True)
class Evidence:
    strategy: str = "momentum 30d, volatility targeted"
    lookback: int = 30
    vol_window: int = 30
    target_vol: float = 0.20
    sharpe_full: float = 0.756
    sharpe_is: float = 0.956
    sharpe_oos: float = 0.482
    max_dd: float = -0.395
    calmar: float = 0.872
    dsr: float = 0.743
    spa_p: float = 0.437
    pbo: float = 0.607
    n_trials: int = 42
    benchmark: str = "BTC buy-and-hold, vol-targeted"
    benchmark_sharpe: float = 0.538

    @property
    def conviction(self) -> float:
        """Fraction of full size the evidence justifies, in [0, 1].

        Two independent haircuts, multiplied:

        `2 * dsr - 1` maps the Deflated Sharpe onto [-1, 1] and floors at zero --
        DSR is the probability the true Sharpe beats the selection-adjusted
        threshold, so 0.5 is a coin flip and deserves nothing. At DSR 0.743 this
        contributes 0.486.

        `1 - spa_p` credits the Superior Predictive Ability test, which asks
        whether the *best* of 42 variants beats the benchmark by more than the
        search explains. At p 0.437 it contributes 0.563.

        Together: about 0.27. A quarter of full size for an edge that looks good
        and cannot be shown to be real -- which is the honest answer, and roughly
        the fractional-Kelly haircut one would apply to an estimate this noisy.
        """
        return float(max(0.0, 2.0 * self.dsr - 1.0) * max(0.0, 1.0 - self.spa_p))

    @property
    def verdict(self) -> str:
        if self.spa_p < 0.05 and self.dsr > 0.95:
            return "supported"
        if self.sharpe_oos > 0 and self.sharpe_full > self.benchmark_sharpe:
            return "unproven"
        return "unsupported"


EVIDENCE = Evidence()


@dataclass
class Position:
    symbol: str
    momentum_z: float          # trailing 30d log return, standardised
    direction: int             # +1 long, -1 short, 0 flat
    realised_vol: float        # annualised
    raw_weight: float          # before the conviction haircut
    weight: float              # after it -- what to actually hold
    notional: float
    price: float
    funding_daily: float       # positive = this position pays
    funding_cost_30d: float    # dollars over a 30-day hold at current rate
    liquidation: float | None
    in_universe: bool

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Book:
    asof: pd.Timestamp
    equity: float
    conviction: float
    positions: list[Position]
    gross: float
    net: float
    portfolio_vol: float
    funding_cost_30d: float
    evidence: Evidence
    warnings: list[str]

    def as_dict(self) -> dict:
        return {
            "asof": self.asof.isoformat(),
            "equity": self.equity,
            "conviction": self.conviction,
            "gross": self.gross,
            "net": self.net,
            "portfolio_vol": self.portfolio_vol,
            "funding_cost_30d": self.funding_cost_30d,
            # `asdict` serialises fields only, so the two derived values the UI
            # depends on -- the haircut and the verdict -- have to be added by
            # hand or they arrive as undefined and the evidence line renders blank.
            "evidence": {**asdict(self.evidence),
                         "conviction": self.evidence.conviction,
                         "verdict": self.evidence.verdict},
            "warnings": self.warnings,
            "positions": [p.as_dict() for p in self.positions],
        }


def _panel_from_universe(panel_obj, asof, top_n, lookback_days, use_live):
    """Symbols in the point-in-time universe, and their complete-bar closes."""
    members = universe.select_at(panel_obj, asof, top_n=top_n)
    if not members:
        return [], pd.DataFrame()
    if use_live:
        closes = live.panel(members, "1d", lookback_days, now=asof)
    else:
        closes = pd.DataFrame(
            {s: panel_obj.bars[s]["close"] for s in members if s in panel_obj.bars}
        ).sort_index()
        closes = closes.loc[closes.index <= asof]
    return members, closes


def build_book(
    panel_obj: universe.Panel,
    equity: float = 10_000.0,
    asof: pd.Timestamp | None = None,
    top_n: int = 25,
    leverage: float = 1.0,
    conviction: float | None = None,
    evidence: Evidence = EVIDENCE,
    use_live: bool = True,
    lookback_days: int = 400,
) -> Book:
    """Compute what the tested strategy says to hold, sized by the evidence.

    `use_live=False` computes the book purely from the cached archive, which is
    how the parity test replays a historical date and compares against the
    backtest's own positions.
    """
    asof = asof or pd.Timestamp.now(tz="UTC").normalize()
    conv = evidence.conviction if conviction is None else float(np.clip(conviction, 0.0, 1.0))
    warnings: list[str] = []

    members, closes = _panel_from_universe(panel_obj, asof, top_n, lookback_days, use_live)
    if closes.empty or closes.shape[0] < evidence.lookback + evidence.vol_window:
        return Book(asof, equity, conv, [], 0.0, 0.0, 0.0, 0.0, evidence,
                    ["insufficient history to compute the book"])

    # THE SAME CALLS THE BACKTEST MAKES. Do not reimplement these.
    rets = closes.pct_change(fill_method=None)
    raw = signals.tsmom(closes, evidence.lookback, evidence.vol_window, scale="vol")
    targeted = signals.vol_target(raw, rets, evidence.target_vol, evidence.vol_window)

    # Cap gross at 1.0 exactly as portfolio.backtest does, before the haircut, so
    # the conviction multiplier scales a book identical to the tested one.
    gross_raw = targeted.abs().sum(axis=1)
    scale = (1.0 / gross_raw).clip(upper=1.0).replace([np.inf, -np.inf], 1.0).fillna(1.0)
    targeted = targeted.mul(scale, axis=0)

    last = targeted.index[-1]
    row = targeted.loc[last]
    mom = np.log(closes).diff(evidence.lookback).loc[last]
    vol = signals.realised_vol(rets, evidence.vol_window).loc[last]

    funding = live.current_funding() if use_live else pd.DataFrame()
    prices = closes.loc[last]

    positions: list[Position] = []
    for sym in closes.columns:
        w_raw = float(row.get(sym, 0.0) or 0.0)
        if not np.isfinite(w_raw):
            w_raw = 0.0
        w = w_raw * conv
        px = float(prices.get(sym, np.nan))
        if use_live and not funding.empty and sym in funding.index:
            px = float(funding.loc[sym, "mark"])
            f_daily = float(funding.loc[sym, "funding_daily"])
        else:
            f_daily = 0.0

        notional = w * equity * leverage
        # A long pays positive funding; a short receives it. Same convention as
        # portfolio.backtest, pinned by a test in both paths.
        cost_30d = notional * f_daily * 30.0
        liq = (grid.liquidation_price(px, leverage)
               if (leverage > 1 and w > 0 and np.isfinite(px)) else None)

        positions.append(Position(
            symbol=sym,
            momentum_z=float(mom.get(sym, np.nan)),
            direction=int(np.sign(w_raw)),
            realised_vol=float(vol.get(sym, np.nan)),
            raw_weight=w_raw,
            weight=w,
            notional=notional,
            price=px,
            funding_daily=f_daily,
            funding_cost_30d=cost_30d,
            liquidation=liq,
            in_universe=sym in members,
        ))

    positions.sort(key=lambda p: -abs(p.weight))
    live_pos = [p for p in positions if abs(p.weight) > 1e-9]

    gross = sum(abs(p.weight) for p in live_pos)
    net = sum(p.weight for p in live_pos)
    port_vol = _portfolio_vol(rets, {p.symbol: p.weight for p in live_pos})
    fund_total = sum(p.funding_cost_30d for p in live_pos)

    if conv > evidence.conviction + 1e-9:
        warnings.append(
            f"Conviction {conv:.0%} exceeds the {evidence.conviction:.0%} the evidence supports "
            f"(DSR {evidence.dsr:.2f}, SPA p {evidence.spa_p:.2f})."
        )
    if fund_total > 0:
        warnings.append(f"This book pays ${fund_total:,.0f} of funding over 30 days at current rates.")
    if not live_pos:
        warnings.append("Momentum is flat across the universe: the strategy holds nothing today.")

    return Book(asof=last, equity=equity, conviction=conv, positions=positions,
                gross=gross, net=net, portfolio_vol=port_vol,
                funding_cost_30d=fund_total, evidence=evidence, warnings=warnings)


def _portfolio_vol(returns: pd.DataFrame, weights: dict[str, float], window: int = 60) -> float:
    """Annualised volatility of the weighted book, using the covariance matrix.

    Summing individual volatilities would overstate risk badly -- crypto is
    heavily correlated, but not perfectly, and the diversification is real.
    """
    if not weights:
        return 0.0
    cols = [c for c in weights if c in returns.columns]
    if not cols:
        return 0.0
    w = np.array([weights[c] for c in cols])
    cov = returns[cols].tail(window).cov().to_numpy()
    if not np.isfinite(cov).all():
        return float("nan")
    var = float(w @ cov @ w)
    return float(np.sqrt(max(var, 0.0)) * np.sqrt(365.0))


def regime_panel(symbol: str = "BTCUSDT", interval: str = "4h",
                 use_live: bool = True, bars: pd.DataFrame | None = None) -> dict:
    """Is there anything to trade here today?

    Shown above the book because it answers a prior question: a mean-reversion
    thesis needs VR < 1 and a trend thesis needs VR > 1. On BTC at 1H-4H the
    audit measured neither -- VR 0.94-1.00 with every |z| < 2, a random walk.
    """
    df = bars if bars is not None else live.series(symbol, interval, 400)
    if df is None or len(df) < 300:
        return {"symbol": symbol, "interval": interval, "rows": [], "verdict": "insufficient data"}
    r = np.diff(np.log(df["close"].to_numpy()))
    prof = regime.vr_profile(r)
    trend = int((prof.regime == "trend").sum())
    revert = int((prof.regime == "revert").sum())
    verdict = ("trending" if trend > revert and trend > 0
               else "mean-reverting" if revert > 0 else "random walk")
    return {
        "symbol": symbol,
        "interval": interval,
        "asof": df.index[-1].isoformat(),
        "hurst": regime.hurst(np.log(df["close"].to_numpy())),
        "verdict": verdict,
        "rows": [{"q": int(x.q), "vr": float(x.vr), "z": float(x.z), "regime": x.regime}
                 for x in prof.itertuples()],
    }
