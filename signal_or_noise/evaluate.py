"""Inference that is allowed to reject: DSR, PBO, SPA, walk-forward.

A Sharpe ratio computed on the best of many tried variants is not evidence. The
whole point of this module is to price in how much searching produced the number,
and to compare against a benchmark rather than against zero.

    Deflated Sharpe Ratio      Bailey & Lopez de Prado (2014). Asks: given that I
                               tried N variants on T observations, with these
                               higher moments, what is the probability the true
                               Sharpe exceeds zero? Falls as N rises, which is
                               why `n_trials` is counted automatically rather
                               than supplied by hand.

    PBO via CSCV               Bailey, Borwein, Lopez de Prado & Zhu (2016).
                               Splits the sample into chunks, and across every
                               in-sample/out-of-sample partition asks how often
                               the in-sample winner lands below median
                               out-of-sample. PBO near 0.5 means selection is
                               noise.

    Hansen SPA                 Hansen (2005), refining White's (2000) Reality
                               Check. Tests the *best* strategy in a set against
                               a benchmark while accounting for the whole set
                               having been searched.

    Purged walk-forward        Lopez de Prado (2018). Overlapping lookback
                               windows leak information across a naive train/test
                               boundary; purge and embargo remove the overlap.

Harvey, Liu & Zhu (2016) argue that a newly claimed factor should clear t > 3
rather than the customary 2; `t_stat` is reported so that bar is visible.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

EULER = 0.5772156649015329


def sharpe(returns: np.ndarray | pd.Series, periods: float = 365.0) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if r.size < 2 or r.std(ddof=1) == 0:
        return float("nan")
    return float(r.mean() / r.std(ddof=1) * np.sqrt(periods))


def t_stat(returns: np.ndarray | pd.Series) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if r.size < 2 or r.std(ddof=1) == 0:
        return float("nan")
    return float(r.mean() / (r.std(ddof=1) / np.sqrt(r.size)))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """E[max Sharpe] across `n_trials` independent strategies with no real edge.

    The benchmark a strategy must beat purely to be interesting. Bailey & Lopez
    de Prado's Gumbel approximation: search hard enough and a Sharpe of 1 is the
    expected outcome of luck, not evidence of anything.
    """
    if n_trials < 2 or not np.isfinite(sr_variance) or sr_variance <= 0:
        return 0.0
    n = float(n_trials)
    q1 = stats.norm.ppf(1.0 - 1.0 / n)
    q2 = stats.norm.ppf(1.0 - 1.0 / (n * np.e))
    return float(np.sqrt(sr_variance) * ((1.0 - EULER) * q1 + EULER * q2))


def deflated_sharpe(
    returns: np.ndarray | pd.Series,
    n_trials: int,
    sr_variance: float | None = None,
    benchmark_sr: float | None = None,
    periods: float = 365.0,
) -> dict:
    """Probability the true Sharpe beats the selection-adjusted threshold.

    Works in per-observation Sharpe units internally -- the annualisation factor
    cancels in the test statistic, and mixing the two is a common way to get a
    wrong answer that still looks plausible.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    T = r.size
    if T < 20 or r.std(ddof=1) == 0:
        return {"dsr": float("nan"), "sr": float("nan"), "sr0": float("nan"), "T": T}

    sr = r.mean() / r.std(ddof=1)            # per-observation
    g3 = float(stats.skew(r))
    g4 = float(stats.kurtosis(r, fisher=False))

    if benchmark_sr is not None:
        sr0 = benchmark_sr / np.sqrt(periods)
    else:
        v = sr_variance if sr_variance is not None else (1.0 / T)
        sr0 = expected_max_sharpe(n_trials, v)

    denom = 1.0 - g3 * sr + ((g4 - 1.0) / 4.0) * sr**2
    if denom <= 0:
        return {"dsr": float("nan"), "sr": sr * np.sqrt(periods), "sr0": sr0 * np.sqrt(periods), "T": T}

    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(denom)
    return {
        "dsr": float(stats.norm.cdf(z)),
        "sr": float(sr * np.sqrt(periods)),
        "sr0": float(sr0 * np.sqrt(periods)),
        "skew": g3,
        "kurtosis": g4,
        "T": T,
        "n_trials": n_trials,
    }


def pbo_cscv(returns_matrix: pd.DataFrame, n_splits: int = 12) -> dict:
    """Probability of Backtest Overfitting by combinatorially symmetric CV.

    `returns_matrix`: one column per strategy variant, aligned rows.

    For every way of splitting the chunks into equal in-sample and out-of-sample
    halves, pick the in-sample best and record where it ranks out-of-sample. If
    selection carries real information the winner keeps winning; if it is noise,
    its out-of-sample rank is uniform and PBO approaches 0.5.
    """
    df = returns_matrix.dropna(how="all").fillna(0.0)
    if df.shape[1] < 2:
        return {"pbo": float("nan"), "n_combos": 0}
    n_splits -= n_splits % 2
    if n_splits < 4:
        n_splits = 4

    chunks = np.array_split(np.arange(len(df)), n_splits)
    half = n_splits // 2
    logits = []

    for combo in combinations(range(n_splits), half):
        is_idx = np.concatenate([chunks[c] for c in combo])
        oos_idx = np.concatenate([chunks[c] for c in range(n_splits) if c not in combo])
        is_sr = df.iloc[is_idx].apply(lambda c: sharpe(c, 1.0))
        oos_sr = df.iloc[oos_idx].apply(lambda c: sharpe(c, 1.0))
        if not np.isfinite(is_sr).any() or not np.isfinite(oos_sr).any():
            continue
        best = is_sr.idxmax()
        # Relative rank of the IS winner among OOS results, in (0, 1).
        rank = oos_sr.rank(pct=True)[best]
        rank = min(max(rank, 1e-6), 1 - 1e-6)
        logits.append(np.log(rank / (1 - rank)))

    if not logits:
        return {"pbo": float("nan"), "n_combos": 0}
    logits = np.asarray(logits)
    return {
        "pbo": float(np.mean(logits <= 0)),
        "median_logit": float(np.median(logits)),
        "n_combos": int(logits.size),
    }


def _stationary_bootstrap_idx(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    p = 1.0 / mean_block
    out = np.empty(n, dtype=np.int64)
    i = 0
    while i < n:
        start = rng.integers(0, n)
        length = min(rng.geometric(p), n - i)
        out[i : i + length] = (start + np.arange(length)) % n
        i += length
    return out


def hansen_spa(
    strategies: pd.DataFrame,
    benchmark: pd.Series,
    n_boot: int = 1000,
    mean_block: float = 20.0,
    seed: int = 0,
) -> dict:
    """Hansen's (2005) Superior Predictive Ability test.

    Null: no strategy in the set beats the benchmark. Rejecting it means the best
    performer is better than the benchmark by more than the search can explain --
    which is a far stronger statement than one strategy having a good Sharpe.

    Hansen's refinement over White's Reality Check is the recentring below, which
    stops strategies that are obviously bad from making the null so easy to
    reject that the test loses power.
    """
    d = strategies.sub(benchmark, axis=0).dropna(how="all").fillna(0.0)
    n, k = d.shape
    if n < 30 or k < 1:
        return {"spa_p": float("nan"), "best": None, "n": n}

    mu = d.mean().to_numpy()
    sd = d.std(ddof=1).to_numpy()
    sd = np.where(sd > 0, sd, np.nan)
    t_obs = np.sqrt(n) * mu / sd
    t_max = float(np.nanmax(t_obs))

    # Recentre: strategies too far below the benchmark to matter are pinned to
    # zero rather than being allowed to inflate the null distribution.
    threshold = -np.sqrt(2.0 * np.log(np.log(n)) / n) * sd
    mu_c = np.where(mu >= threshold, mu, 0.0)

    rng = np.random.default_rng(seed)
    arr = d.to_numpy()
    boot_max = np.empty(n_boot)
    for b in range(n_boot):
        idx = _stationary_bootstrap_idx(n, mean_block, rng)
        bmu = arr[idx].mean(axis=0)
        boot_max[b] = np.nanmax(np.sqrt(n) * (bmu - mu_c) / sd)

    p = float((np.sum(boot_max >= t_max) + 1.0) / (n_boot + 1.0))
    return {
        "spa_p": p,
        "t_max": t_max,
        "best": str(d.columns[int(np.nanargmax(t_obs))]),
        "n": n,
        "k": k,
    }


@dataclass
class Split:
    train: pd.DatetimeIndex
    test: pd.DatetimeIndex


def walk_forward_splits(
    index: pd.DatetimeIndex,
    n_splits: int = 5,
    embargo: int = 10,
    purge: int = 30,
) -> list[Split]:
    """Expanding-window splits with a purged, embargoed gap.

    `purge` should cover the longest signal lookback: without it the last training
    observations share input data with the first test observations, and the test
    set is no longer out of sample.
    """
    n = len(index)
    fold = n // (n_splits + 1)
    out = []
    for i in range(1, n_splits + 1):
        train_end = fold * i
        test_start = train_end + purge + embargo
        test_end = min(train_end + fold + purge + embargo, n)
        if test_start >= test_end:
            continue
        out.append(Split(index[:train_end], index[test_start:test_end]))
    return out
