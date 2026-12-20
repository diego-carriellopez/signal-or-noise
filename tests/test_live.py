"""Live data layer: the seam between the archive and the exchange.

Both failure modes here are silent. A partial bar produces a signal that quietly
drifts through the day; a missed gap produces a series that looks continuous and
isn't. Neither raises anything on its own.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from signal_or_noise import live
from signal_or_noise.live import LiveDataError


def _bars(start: str, n: int, freq: str = "1D", price: float = 100.0) -> pd.DataFrame:
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    px = price + np.arange(n, dtype=float)
    return pd.DataFrame(
        {"open": px, "high": px + 1, "low": px - 1, "close": px,
         "volume": 1.0, "quote_volume": 1.0, "count": 1},
        index=idx,
    )


def _split(start: str, n: int, archive_end: int, rest_start: int, freq: str = "1D"):
    """One price series cut into an archive part and an overlapping REST part.

    Slicing a single series is the point: two independently generated fixtures
    would disagree on the shared dates, which is a different scenario (and the
    one `test_stitch_raises_when_sources_disagree` covers).
    """
    full = _bars(start, n, freq)
    # `.copy()` is load-bearing: without it both halves are views onto the same
    # block, so a test that perturbs one silently perturbs the other's overlap
    # too, and they keep agreeing when they should not.
    return full.iloc[:archive_end].copy(), full.iloc[rest_start:].copy()


# --- the partial bar ---------------------------------------------------------

def test_partial_bar_is_dropped():
    """A daily bar opening today has not closed, so it must not appear."""
    df = _bars("2026-08-20", 8)              # last bar opens 2026-08-27
    now = pd.Timestamp("2026-08-27 13:00", tz="UTC")
    out = live.drop_partial(df, "1d", now=now)
    assert out.index[-1] == pd.Timestamp("2026-08-26", tz="UTC")
    assert len(out) == len(df) - 1


def test_completed_bar_is_kept():
    df = _bars("2026-08-20", 8)
    now = pd.Timestamp("2026-08-28 00:00", tz="UTC")   # 08-27 has now closed
    assert live.drop_partial(df, "1d", now=now).index[-1] == pd.Timestamp("2026-08-27", tz="UTC")


def test_signal_is_stable_within_the_day():
    """The point of dropping it: two queries hours apart must agree.

    With the forming bar included, a 30-day momentum recomputed at noon and at
    18:00 would differ, so the dashboard would contradict itself and neither
    value would match the backtest."""
    base = _bars("2026-06-01", 90)
    morning, evening = base.copy(), base.copy()
    evening.iloc[-1, evening.columns.get_loc("close")] *= 1.25   # today moved hard

    a = live.drop_partial(morning, "1d", now=pd.Timestamp("2026-08-29 09:00", tz="UTC"))
    b = live.drop_partial(evening, "1d", now=pd.Timestamp("2026-08-29 21:00", tz="UTC"))
    assert a["close"].iloc[-1] == b["close"].iloc[-1]


def test_4h_interval_boundary():
    idx = pd.date_range("2026-08-27 00:00", periods=4, freq="4h", tz="UTC")
    df = pd.DataFrame({"close": [1.0, 2, 3, 4]}, index=idx)
    out = live.drop_partial(df, "4h", now=pd.Timestamp("2026-08-27 13:30", tz="UTC"))
    assert out.index[-1] == pd.Timestamp("2026-08-27 08:00", tz="UTC")


# --- the seam ----------------------------------------------------------------

def test_stitch_prefers_archive_on_overlap():
    """Archive wins on shared bars: it is what the backtest ran on, so preferring
    it keeps live and historical numbers identical by construction."""
    # 41 days of one series: archive holds the first 31, REST the last 13,
    # overlapping by 3 -- the shape observed live on BTCUSDT.
    archive, rest = _split("2026-07-01", 41, archive_end=31, rest_start=28)
    assert len(archive.index.intersection(rest.index)) == 3
    out = live.stitch(archive, rest, "1d")
    assert out.index.is_monotonic_increasing
    assert not out.index.has_duplicates
    assert out.loc[archive.index[-1], "close"] == archive["close"].iloc[-1]
    assert out.index[-1] == rest.index[-1]


def test_stitch_raises_on_a_gap():
    """Missing bars must fail loudly rather than be interpolated into a series
    that looks continuous."""
    archive = _bars("2026-07-01", 10)
    rest = _bars("2026-08-01", 10)
    with pytest.raises(LiveDataError, match="missing"):
        live.stitch(archive, rest, "1d")


def test_stitch_raises_when_sources_disagree():
    archive, rest = _split("2026-07-01", 41, archive_end=31, rest_start=28)
    rest.loc[:, "close"] *= 1.30
    with pytest.raises(LiveDataError, match="disagree"):
        live.stitch(archive, rest, "1d")


def test_stitch_tolerates_empty_sides():
    a = _bars("2026-07-01", 5)
    assert live.stitch(a, pd.DataFrame(), "1d").equals(a)
    assert live.stitch(pd.DataFrame(), a, "1d").equals(a)


def test_adjacent_bars_stitch_without_overlap():
    """No shared bars but no missing ones either -- a clean join, not an error."""
    archive = _bars("2026-07-01", 10)
    rest = _bars("2026-07-11", 5)
    out = live.stitch(archive, rest, "1d")
    assert len(out) == 15


# --- cache -------------------------------------------------------------------

def test_cache_expires():
    c = live._Cache(ttl=0.0)
    c.put("k", 1)
    assert c.get("k") is None
    c2 = live._Cache(ttl=60.0)
    c2.put("k", 1)
    assert c2.get("k") == 1
