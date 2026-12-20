"""Candidate alpha signals, each traceable to a published result.

Every signal is a function from a panel of prices (and funding) to a panel of
target positions in [-1, 1], where the value at row `t` may only use information
through `t`. Positions are applied to the return from `t` to `t+1` by
`portfolio.py`, which does the shifting -- signals never shift for themselves,
because a signal that lags itself and an engine that also lags would double-count
and silently destroy the effect.

Sources:

S1  Time-series momentum      Moskowitz, Ooi & Pedersen (2012, JFE) across 58
                              futures markets; Hurst, Ooi & Pedersen (2017) over
                              110 years; Liu & Tsyvinski (2021, RFS) find 1-4
                              week momentum in crypto specifically.
S2  Cross-sectional momentum  Liu, Tsyvinski & Wu (2022, JF) build a crypto
                              three-factor model in which momentum is a priced
                              factor alongside market and size.
S3  Funding carry             Koijen, Moskowitz, Pedersen & Vrugt (2018, JFE)
                              show carry predicts returns across every asset
                              class tested. A perpetual's funding rate is its
                              carry, directly observable and paid every 8h.
S4  Volatility targeting      Moreira & Muir (2017, JF); Harvey et al. (2018,
                              JPM). Scaling exposure inversely to recent
                              volatility raises Sharpe, because volatility is
                              persistent and forecastable while returns are not.

The documents this project began with never mention funding even as a *cost*,
which on a perpetual is both the largest recurring drag on a held position and,
inverted, the most defensible crypto-specific return source.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ANNUAL = 365.0


def realised_vol(returns: pd.DataFrame, window: int = 30, min_periods: int = 20) -> pd.DataFrame:
    """Trailing annualised volatility, causal."""
    return returns.rolling(window, min_periods=min_periods).std() * np.sqrt(ANNUAL)


def _zscore(x: pd.DataFrame, window: int, min_periods: int) -> pd.DataFrame:
    m = x.rolling(window, min_periods=min_periods).mean()
    s = x.rolling(window, min_periods=min_periods).std()
    return (x - m) / s.replace(0.0, np.nan)


# --- S1: time-series momentum ------------------------------------------------

def tsmom(
    closes: pd.DataFrame,
    lookback: int = 30,
    vol_window: int = 30,
    scale: str = "vol",
) -> pd.DataFrame:
    """Sign of the trailing `lookback` return, optionally risk-scaled.

    Moskowitz et al. use sign(past 12m) scaled to constant volatility. The
    volatility scaling is not cosmetic: without it the panel's position sizes are
    dominated by whichever coin is most volatile, and the result measures that
    coin rather than the momentum effect.
    """
    past = np.log(closes).diff(lookback)
    if scale == "sign":
        sig = np.sign(past)
    elif scale == "vol":
        r = np.log(closes).diff()
        vol = realised_vol(r, vol_window)
        sig = np.sign(past) * (0.20 / vol).clip(upper=3.0)
    elif scale == "zscore":
        sig = _zscore(past, 180, 60).clip(-2, 2) / 2.0
    else:
        raise ValueError(f"unknown scale {scale!r}")
    return sig.replace([np.inf, -np.inf], np.nan)


# --- S2: cross-sectional momentum --------------------------------------------

def xsmom(
    closes: pd.DataFrame,
    lookback: int = 30,
    quantile: float = 0.3,
    skip: int = 0,
) -> pd.DataFrame:
    """Long the top `quantile` of trailing returns, short the bottom, dollar-neutral.

    `skip` omits the most recent bars, the standard guard against short-horizon
    reversal contaminating a momentum signal (Jegadeesh & Titman 1993).
    """
    past = np.log(closes).diff(lookback)
    if skip:
        past = past.shift(skip)
    n_valid = past.notna().sum(axis=1)

    # Select by *count*, not by percentile threshold. Percentile boundaries are
    # not symmetric on small panels -- with 10 assets, `rank >= 0.7` takes four
    # names while `rank <= 0.3` takes three, leaving the "dollar-neutral" leg
    # net long and quietly turning the signal into a market bet.
    k = (n_valid * quantile).apply(np.floor).clip(lower=1).astype(int)
    rank = past.rank(axis=1, ascending=True, method="first")

    long = rank.gt(n_valid - k, axis=0).astype(float)
    short = rank.le(k, axis=0).astype(float)
    sig = (long - short).where(past.notna())

    # Normalise so gross exposure is 1 regardless of how many coins are live.
    gross = sig.abs().sum(axis=1).replace(0.0, np.nan)
    sig = sig.div(gross, axis=0)
    return sig.where(n_valid >= 5)


# --- S3: funding carry -------------------------------------------------------

def funding_carry(
    funding: pd.DataFrame,
    window: int = 21,
    threshold: float = 0.0,
    cap: float = 1.0,
) -> pd.DataFrame:
    """Short the perp when funding is persistently positive, and vice versa.

    Positive funding means longs pay shorts, so a short position *receives* it.
    The signal is therefore the negative of smoothed funding: rich funding implies
    a short.

    Smoothing over `window` settlements rather than trading the latest print is
    deliberate -- a single 8h funding value is dominated by transient positioning,
    while the persistent component is what carry theory says is compensated.

    This is a *carry* signal, not a market-neutral basis trade: the position still
    carries price risk, which `portfolio.py` charges it for. Hedging it against
    spot is a separate construction.
    """
    smooth = funding.rolling(window, min_periods=max(3, window // 3)).mean()
    sig = -np.sign(smooth) * (smooth.abs() / smooth.abs().rolling(180, min_periods=60).mean())
    sig = sig.replace([np.inf, -np.inf], np.nan).clip(-cap, cap)
    return sig.where(smooth.abs() > threshold, 0.0)


# --- S4: volatility targeting overlay ----------------------------------------

def vol_target(
    signal: pd.DataFrame,
    returns: pd.DataFrame,
    target_vol: float = 0.20,
    window: int = 30,
    max_leverage: float = 3.0,
) -> pd.DataFrame:
    """Scale a signal so each position runs at `target_vol` annualised.

    Moreira & Muir (2017): volatility is persistent and predictable while
    expected returns are not, so scaling down after volatility rises and up after
    it falls raises Sharpe. The leverage cap matters in crypto, where a quiet
    stretch can imply absurd size just before a regime break.
    """
    vol = realised_vol(returns, window)
    scalar = (target_vol / vol).clip(upper=max_leverage)
    return (signal * scalar).replace([np.inf, -np.inf], np.nan)


# --- benchmarks --------------------------------------------------------------

def buy_and_hold(closes: pd.DataFrame, asset: str | None = None) -> pd.DataFrame:
    """Always-long. The bar every strategy has to clear."""
    sig = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    if asset is None:
        sig[:] = 1.0 / max(1, closes.shape[1])
    else:
        sig[asset] = 1.0
    return sig.where(closes.notna())


def vol_targeted_bh(closes: pd.DataFrame, asset: str | None = None,
                    target_vol: float = 0.20, window: int = 30) -> pd.DataFrame:
    """Volatility-targeted buy-and-hold: the benchmark the user chose.

    Comparing a risk-managed strategy against raw buy-and-hold flatters it, since
    much of the improvement is just lower exposure. Targeting the benchmark to the
    same volatility removes that advantage and isolates genuine timing skill.
    """
    r = np.log(closes).diff()
    return vol_target(buy_and_hold(closes, asset), r, target_vol, window)
