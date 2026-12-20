"""Detector correctness, and above all: proof that it cannot see the future."""

from __future__ import annotations

import numpy as np
import pytest

from signal_or_noise.pivots import HIGH, LOW, alternating, confirmed_by, zigzag


def _series(points, steps=12):
    """Interpolate a piecewise-linear path through `points` into OHLC arrays."""
    path = []
    for a, b in zip(points, points[1:]):
        path.extend(np.linspace(a, b, steps, endpoint=False))
    path.append(points[-1])
    arr = np.array(path)
    return arr, arr  # degenerate bars: high == low, so fills are unambiguous


def test_finds_obvious_swings():
    high, low = _series([100, 150, 110, 190, 140, 220])
    pv = zigzag(high, low, 0.10)
    kinds = [p.kind for p in pv]
    prices = [round(p.price) for p in pv]
    assert kinds == [HIGH, LOW, HIGH, LOW]
    assert prices == [150, 110, 190, 140]


def test_ignores_moves_below_threshold():
    # 5% wiggles must not register when the threshold is 20%.
    high, low = _series([100, 105, 100, 105, 100, 105])
    assert zigzag(high, low, 0.20) == []


def test_final_extreme_is_not_emitted():
    """The last leg is unconfirmed, so it must not appear. Emitting it is the
    classic look-ahead leak: at the right edge you cannot know it was a top."""
    high, low = _series([100, 150, 110, 300])
    pv = zigzag(high, low, 0.10)
    assert all(p.price != 300 for p in pv)
    assert [p.kind for p in pv] == [HIGH, LOW]


def test_alternation_and_ordering_invariants():
    rng = np.random.default_rng(7)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 4000)))
    for pct in (0.02, 0.05, 0.10):
        pv = zigzag(px, px, pct)
        assert alternating(pv), f"invariant broken at pct={pct}"


def test_knowable_at_never_precedes_extreme():
    rng = np.random.default_rng(11)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, 3000)))
    for p in zigzag(px, px, 0.05):
        assert p.knowable_at > p.bar_idx, "a pivot cannot be confirmed on its own bar"


@pytest.mark.parametrize("pct", [0.03, 0.05, 0.10])
def test_streaming_equals_batch(pct):
    """THE causality test.

    Replay the series prefix by prefix, as a live trader would see it, and
    require that the pivots available at bar i are exactly those the batch
    detector marks `knowable_at <= i` -- same bars, same prices, same kinds.

    If the batch detector ever used information from beyond `knowable_at`, the
    two views would diverge here. Everything downstream gates entries on
    `knowable_at`, so this test is what licenses that gate.
    """
    rng = np.random.default_rng(23)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 900)))
    full = zigzag(px, px, pct)
    assert full, "fixture produced no pivots; test would be vacuous"

    for i in range(1, len(px)):
        live = zigzag(px[: i + 1], px[: i + 1], pct)
        expect = confirmed_by(full, i)
        assert [(p.bar_idx, p.knowable_at, p.kind) for p in live] == [
            (p.bar_idx, p.knowable_at, p.kind) for p in expect
        ], f"streaming/batch divergence at bar {i}"


def test_confirmation_lag_is_material():
    """Sanity on the premise: if lag were ~0, look-ahead would not matter much.
    On real-shaped data it is many bars, which is why the gate is load-bearing."""
    rng = np.random.default_rng(5)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 5000)))
    lags = [p.lag for p in zigzag(px, px, 0.05)]
    assert np.median(lags) >= 3, f"median confirmation lag suspiciously low: {np.median(lags)}"
