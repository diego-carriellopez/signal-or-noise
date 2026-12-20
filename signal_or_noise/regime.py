"""Regime diagnostics: is there anything here to trade?

Before asking which strategy performs best, it is worth asking whether the series
supports the *kind* of bet a strategy makes. A grid sells mean reversion; trend
following buys persistence. The variance ratio measures exactly that axis, so it
decides which family can work before any backtest is run.

    VR(q) < 1   returns reverse   -> mean-reversion strategies have something to sell
    VR(q) = 1   random walk       -> neither family has an edge; only costs remain
    VR(q) > 1   returns persist   -> trend following has something to buy

Run on BTC this produced the finding that drives the whole project: at 1H and 4H
out to ~11 days, VR sits in 0.94-1.00 with |z| < 2 everywhere. There is no mean
reversion at the horizon a grid operates on, which is why no amount of parameter
tuning could have rescued the course's strategy.

The z-statistic is Lo & MacKinlay's (1988) heteroskedasticity-robust form. The
homoskedastic version is not usable here: crypto volatility clusters violently,
and under that violation the simple statistic rejects the random walk far too
often -- it would have manufactured evidence of structure that is not there.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def variance_ratio(returns: np.ndarray, q: int) -> tuple[float, float]:
    """(VR, robust z) for aggregation horizon `q`. Lo & MacKinlay (1988)."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = r.size
    if n < 4 * q:
        return float("nan"), float("nan")

    mu = r.mean()
    dev = r - mu
    ss = np.sum(dev**2)
    var1 = ss / (n - 1)
    rq = np.convolve(r, np.ones(q), "valid")
    varq = np.sum((rq - q * mu) ** 2) / ((n - q + 1) * q)
    if var1 == 0:
        return float("nan"), float("nan")
    vr = varq / var1

    # Robust variance: a weighted sum of squared-return autocovariances, so
    # volatility clustering inflates the standard error instead of the statistic.
    theta = 0.0
    d2 = dev**2
    for j in range(1, q):
        delta = float(d2[j:] @ d2[:-j]) / (ss**2)
        theta += (2.0 * (q - j) / q) ** 2 * delta
    z = (vr - 1.0) / np.sqrt(theta) if theta > 0 else float("nan")
    return float(vr), float(z)


def vr_profile(returns: np.ndarray, horizons=(2, 4, 8, 16, 32, 64)) -> pd.DataFrame:
    rows = [{"q": q, "vr": v, "z": z}
            for q in horizons for v, z in [variance_ratio(returns, q)]]
    out = pd.DataFrame(rows)
    out["regime"] = np.where(out.z > 1.96, "trend",
                      np.where(out.z < -1.96, "revert", "random"))
    return out


def hurst(series: np.ndarray, max_lag: int = 64) -> float:
    """Hurst exponent by rescaled-range / lagged-variance slope.

    H > 0.5 persistent, H < 0.5 anti-persistent, H = 0.5 random walk. Reported
    alongside the variance ratio because it is estimated differently; agreement
    between two estimators is worth more than either alone, and disagreement is
    a signal to trust neither.
    """
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < max_lag * 4:
        return float("nan")
    lags = np.arange(2, max_lag)
    tau = [np.sqrt(np.mean((x[lag:] - x[:-lag]) ** 2)) for lag in lags]
    tau = np.asarray(tau)
    ok = tau > 0
    if ok.sum() < 5:
        return float("nan")
    return float(np.polyfit(np.log(lags[ok]), np.log(tau[ok]), 1)[0])


def rolling_vr(returns: pd.Series, q: int = 8, window: int = 500) -> pd.Series:
    """Trailing variance ratio, for use as a live regime gate.

    Causal by construction: the value at `t` uses only returns up to `t`, so it
    can gate a position without look-ahead.
    """
    def _f(x):
        return variance_ratio(x, q)[0]
    return returns.rolling(window).apply(_f, raw=True)
