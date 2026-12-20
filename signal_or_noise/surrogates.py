"""Surrogate price series: the control group for every distributional claim.

Why this module is the centre of the study.

Run a ZigZag over *any* series -- real prices, a random walk, a sine wave with
noise -- and the retracement ratios it reports will pile up in the middle of
[0, 1]. That is forced by the detector: a leg must reverse by `pct` to register
at all, and it cannot retrace much beyond the prior leg without the pivot
sequence rearranging. So a histogram of real retracements peaking near 0.618
demonstrates nothing whatsoever on its own, and "look how often price reacts at
the golden ratio" is the single most common way Fibonacci analysis fools itself.

The fix is the one Batchelor & Ramyar (2006) used on the Dow: build surrogate
series that keep everything about the data *except* the structure being claimed,
push them through the identical detector and scanner, and ask whether the real
statistic lands outside the surrogate distribution.

Two surrogate families, because they destroy different things and agreement
between them is much stronger evidence than either alone:

`stationary_bootstrap`  Politis-Romano resampling of bar-level returns in blocks
                        of geometrically distributed length. Preserves the return
                        distribution (fat tails) and, within blocks, volatility
                        clustering. Destroys long-range wave structure.

`iaaft`                 Iterative amplitude-adjusted Fourier transform. Preserves
                        the amplitude distribution *and* the power spectrum, i.e.
                        all linear autocorrelation. Destroys nonlinear structure
                        such as an ordered impulse-correction sequence.

Both resample whole bars, carrying each bar's internal high/low/open geometry
along with its return, so surrogate bars have realistic intrabar ranges and the
detector sees the same kind of input it sees on real data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _decompose(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Split bars into (log returns, per-bar shape ratios).

    Shape ratios are high/close, low/close, open/close. Carrying them with the
    return keeps each surrogate bar a real bar's geometry rather than a synthetic
    one, so intrabar range -- which drives ZigZag confirmation timing -- stays
    realistic. Because the ratios travel as a row, a surrogate bar is always some
    real bar's shape and cannot come out geometrically impossible.

    Returns `r` of length n-1 (bar 0 has no return into it) alongside shapes of
    length n, so `_rebuild` can anchor the surrogate at the real starting price.
    """
    close = df["close"].to_numpy(float)
    r = np.diff(np.log(close))
    shape = np.column_stack([
        df["high"].to_numpy(float) / close,
        df["low"].to_numpy(float) / close,
        df["open"].to_numpy(float) / close,
    ])
    return r, shape


def _rebuild(r: np.ndarray, shape: np.ndarray, p0: float, index) -> pd.DataFrame:
    """Reconstruct bars from n-1 returns and n shape rows, anchored at p0.

    Anchoring matters: without it the surrogate starts at an arbitrary level set
    by whichever return landed first, and price-level-dependent quantities stop
    being comparable with the real series.
    """
    close = p0 * np.exp(np.concatenate([[0.0], np.cumsum(r)]))
    return pd.DataFrame(
        {
            "open": close * shape[:, 2],
            "high": close * shape[:, 0],
            "low": close * shape[:, 1],
            "close": close,
        },
        index=index,
    )


def stationary_bootstrap_idx(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano index sequence: geometric block lengths, wrapped."""
    p = 1.0 / mean_block
    out = np.empty(n, dtype=np.int64)
    i = 0
    while i < n:
        start = rng.integers(0, n)
        length = min(rng.geometric(p), n - i)
        out[i : i + length] = (start + np.arange(length)) % n
        i += length
    return out


def stationary_bootstrap(
    df: pd.DataFrame, rng: np.random.Generator, mean_block: float = 50.0
) -> pd.DataFrame:
    r, shape = _decompose(df)
    idx = stationary_bootstrap_idx(len(r), mean_block, rng)
    shape_idx = np.concatenate([[0], idx])  # bar 0 keeps its own geometry
    return _rebuild(r[idx], shape[shape_idx], float(df["close"].iloc[0]), df.index)


def iaaft(
    df: pd.DataFrame, rng: np.random.Generator, n_iter: int = 100
) -> pd.DataFrame:
    """IAAFT surrogate of the return series (Schreiber & Schmitz, 1996).

    Alternately enforces the target power spectrum and the target amplitude
    distribution until both are matched. The result has identical linear
    correlation structure to the original but no nonlinear ordering -- so if a
    wave pattern is merely an artifact of autocorrelation, it survives here.
    """
    r, shape = _decompose(df)
    n = len(r)
    target_amp = np.sort(r)
    target_spec = np.abs(np.fft.rfft(r))

    s = rng.permutation(r)
    for _ in range(n_iter):
        # Impose the original power spectrum, keeping the current phases.
        phases = np.angle(np.fft.rfft(s))
        s = np.fft.irfft(target_spec * np.exp(1j * phases), n=n)
        # Impose the original amplitude distribution, keeping the current ranks.
        s = target_amp[np.argsort(np.argsort(s))]

    # Bar shapes are permuted independently: IAAFT constrains the return series,
    # and there is no meaningful spectrum for intrabar geometry.
    perm = rng.permutation(len(shape))
    return _rebuild(s, shape[perm], float(df["close"].iloc[0]), df.index)


GENERATORS = {"bootstrap": stationary_bootstrap, "iaaft": iaaft}


def surrogate_distribution(
    df: pd.DataFrame,
    statistic,
    n: int = 500,
    kind: str = "bootstrap",
    seed: int = 0,
    **kwargs,
) -> np.ndarray:
    """Evaluate `statistic(frame)` over `n` surrogates. Non-finite values drop.

    `statistic` must be the *same* callable applied to the real data -- same
    zigzag threshold, same scanner, same rule variant. Any asymmetry between the
    two paths invalidates the comparison.
    """
    gen = GENERATORS[kind]
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for i in range(n):
        out[i] = statistic(gen(df, rng, **kwargs))
    return out[np.isfinite(out)]


def two_sided_p(observed: float, null: np.ndarray) -> float:
    """Bootstrap p-value with the +1 correction (Davison & Hinkley).

    Never returns 0: with `n` surrogates the smallest reportable p is
    1/(n+1), and claiming anything smaller would overstate the resolution the
    simulation actually has.
    """
    if not np.isfinite(observed) or null.size == 0:
        return float("nan")
    n = null.size
    above = float(np.sum(null >= observed))
    below = float(np.sum(null <= observed))
    return min(1.0, 2.0 * (min(above, below) + 1.0) / (n + 1.0))


def percentile_of(observed: float, null: np.ndarray) -> float:
    """Where the observation sits inside the null, in percent."""
    if not np.isfinite(observed) or null.size == 0:
        return float("nan")
    return float(100.0 * np.mean(null < observed))
