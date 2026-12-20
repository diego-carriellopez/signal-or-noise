"""Fibonacci ratio measurement, with the anchor convention stated explicitly.

"The 1.23 extension of wave 3" is ambiguous in the source documents, and the
ambiguity is not pedantic -- different anchors put the target thousands of
dollars apart on the same chart. So every ratio here names its anchor, and the
grid module is forced to choose a convention by name rather than by accident.

Conventions used throughout:

    retracement(A->B, then B->C) = |C - B| / |B - A|
        How far the reaction gave back. Wave 2 depth, wave 4 depth, wave B depth.

    extension(A->B, then C->D)   = |D - C| / |B - A|
        The projected leg measured in units of the reference leg. This matches
        the documents' usage: they call "wave 3 reaches the 1.0 extension"
        equivalent to "wave 3 is at least as long as wave 1" (doc 1, rule 2), and
        that equivalence only holds under this definition.

Note that under this convention doc 1's rule 2 is a tautology: "W3 must reach the
1.0 fib extension" and "W3 cannot be shorter than W1" are the same statement
written twice. The document presents them as a rule plus an independent
mathematical confirmation of it.
"""

from __future__ import annotations

import numpy as np

# The canonical grid, for snapping observed ratios to the levels traders draw.
# The documents round these to 0.2 / 0.3 / 0.6 / 0.7 / 0.89 / 1.23, which is why
# `LEVELS_DOC` is kept separately -- we test both, since the rounding is large
# enough to move a grid boundary by hundreds of dollars on BTC.
LEVELS_TRUE = np.array([0.236, 0.382, 0.5, 0.618, 0.786, 0.886, 1.0, 1.272, 1.618, 2.618])
LEVELS_DOC = np.array([0.2, 0.3, 0.5, 0.6, 0.7, 0.89, 1.0, 1.23, 1.6])


def retracement(a: float, b: float, c: float) -> float:
    """Fraction of leg a->b given back by b->c. Returns nan on a zero-length leg."""
    leg = b - a
    if leg == 0:
        return float("nan")
    return abs(c - b) / abs(leg)


def extension(a: float, b: float, c: float, d: float) -> float:
    """Length of leg c->d in units of reference leg a->b."""
    leg = b - a
    if leg == 0:
        return float("nan")
    return abs(d - c) / abs(leg)


def project_retracement(a: float, b: float, ratio: float) -> float:
    """Price at `ratio` retracement of leg a->b. E.g. the 0.89 fib of wave 1."""
    return b - ratio * (b - a)


def project_extension(a: float, b: float, c: float, ratio: float) -> float:
    """Price at `ratio` extension of leg a->b, projected from `c`.

    This is TradingView's trend-based extension tool with points (a, b, c), and
    is how the documents' "1.23 extension of W3" is drawn -- with c the end of
    wave 2. Its catch, which the documents never address, is that c is unknown
    while wave 2 is still forming, i.e. exactly when they instruct you to deploy
    the grid and set its take-profit. See `grid.PTopConvention`.
    """
    return c + ratio * (b - a)


def nearest_level(ratio: float, levels: np.ndarray = LEVELS_TRUE) -> tuple[float, float]:
    """(closest level, absolute distance to it). For clustering analysis."""
    if not np.isfinite(ratio):
        return float("nan"), float("nan")
    i = int(np.argmin(np.abs(levels - ratio)))
    return float(levels[i]), float(abs(levels[i] - ratio))


def distance_to_grid(ratios: np.ndarray, levels: np.ndarray = LEVELS_TRUE) -> np.ndarray:
    """Distance from each ratio to its nearest level.

    This is the statistic behind the Fibonacci-clustering test. On its own it is
    meaningless -- a dense enough level grid makes any distribution look close to
    "the levels". It only carries information when compared against the same
    statistic computed on surrogate series, which is what `surrogates.py` is for
    and what Batchelor & Ramyar (2006) did for the Dow.
    """
    r = np.asarray(ratios, dtype=float)
    finite = np.isfinite(r)
    out = np.full(r.shape, np.nan)
    if finite.any():
        out[finite] = np.min(np.abs(r[finite, None] - levels[None, :]), axis=1)
    return out
