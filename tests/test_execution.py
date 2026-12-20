"""Layer 5: cost model, tick measurement, and the spread estimator that failed.

The capacity result is only as good as these pieces, and two of them broke in
ways that produced confident nonsense rather than an error: a spread estimator
off by three orders of magnitude, and a zero denominator that made every
capacity figure -inf.
"""

import numpy as np
import pandas as pd
import pytest

from signal_or_noise import execution


def _bars(n=400, price=100.0, tick=0.01, seed=0):
    rng = np.random.default_rng(seed)
    close = price * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    close = np.round(close / tick) * tick
    high = np.round((close * 1.004) / tick) * tick
    low = np.round((close * 0.996) / tick) * tick
    idx = pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")
    return pd.DataFrame({"open": close, "high": high, "low": low, "close": close,
                         "volume": 1e6, "quote_volume": 1e8, "count": 1000}, index=idx)


# --- tick size ---------------------------------------------------------------

def test_tick_size_recovers_the_real_increment():
    for tick in (0.01, 0.0001, 1.0):
        got = execution.tick_size(_bars(tick=tick, price=100.0))
        assert got == pytest.approx(tick, rel=1e-6), f"expected {tick}, got {got}"


def test_tick_size_is_nan_when_the_price_never_moves():
    """In this panel that means the symbol stopped trading, which must be
    detectable rather than silently become a tick of zero."""
    flat = _bars()
    for c in ("open", "high", "low", "close"):
        flat[c] = 50.0
    assert np.isnan(execution.tick_size(flat))


def test_tick_size_survives_resampling():
    """Unlike Corwin-Schultz, the measured tick is a property of the data and
    must not change with the observer's sampling rate."""
    b = _bars(n=700, tick=0.01)
    weekly = b.resample("7D").agg({"open": "first", "high": "max",
                                   "low": "min", "close": "last"}).dropna()
    assert execution.tick_size(b) == pytest.approx(execution.tick_size(weekly), rel=1e-6)


# --- the rejected estimator ---------------------------------------------------

def test_corwin_schultz_is_not_frequency_invariant_here():
    """Pins WHY it was rejected, so nobody reinstates it.

    A spread is a property of the order book, so a correct estimator does not
    change when you resample. On continuously traded data this one scales with
    the interval, because it is measuring volatility.
    """
    b = _bars(n=1400, tick=0.01)
    chk = execution.frequency_invariance_check(b)
    assert len(chk) >= 2
    v = chk.set_index("interval")["cs_half_spread_bps"]
    assert v.iloc[-1] > 2 * v.iloc[0], (
        "if this ever becomes invariant, re-examine the rejection in "
        "signal_or_noise/execution.py -- it may be usable after all")


def test_corwin_schultz_never_returns_a_negative_spread():
    b = _bars(n=500)
    s = execution.corwin_schultz(b["high"], b["low"]).dropna()
    assert (s >= 0).all()


# --- cost model ---------------------------------------------------------------

def test_impact_grows_as_the_square_root_of_size():
    m = execution.CostModel(taker_fee=0.0, eta=1.0, min_half_spread=0.0)
    adv, sigma = 1e8, 0.02
    c1 = m.cost(1e4, adv, sigma, 0.0)
    c100 = m.cost(1e6, adv, sigma, 0.0)
    # 100x the size is 10x the impact, not 100x
    assert c100 / c1 == pytest.approx(10.0, rel=1e-6)


def test_fee_and_spread_do_not_scale_with_size():
    m = execution.CostModel(taker_fee=0.0005, eta=0.0)
    small = m.cost(1e3, 1e8, 0.02, 0.0001)
    large = m.cost(1e7, 1e8, 0.02, 0.0001)
    assert small == pytest.approx(large), "with eta=0 cost must be size-independent"
    assert small == pytest.approx(0.0005 + 0.0001)


def test_zero_or_negative_adv_does_not_produce_infinity():
    """A symbol that stopped trading has ADV of ZERO, not NaN. The first
    capacity run divided by it and reported -inf return at every account size
    while looking perfectly well-formed."""
    m = execution.CostModel()
    for adv in (0.0, -1.0):
        c = m.cost(1e6, adv, 0.02, 0.0001)
        assert np.isfinite(c), f"adv={adv} produced {c}"
    assert np.isfinite(m.cost(0.0, 1e8, 0.02, 0.0001))


def test_min_half_spread_is_a_floor_not_an_override():
    m = execution.CostModel(taker_fee=0.0, eta=0.0, min_half_spread=0.0001)
    assert m.cost(1e3, 1e8, 0.02, 0.00001) == pytest.approx(0.0001), "floor applies"
    assert m.cost(1e3, 1e8, 0.02, 0.0010) == pytest.approx(0.0010), "wider spread wins"


def test_participation_cap_limits_executable_size():
    m = execution.CostModel(participation_cap=0.10)
    assert m.capped_notional(1e9, 1e8) == pytest.approx(1e7)
    assert m.capped_notional(1e5, 1e8) == pytest.approx(1e5), "small order passes"
    assert m.capped_notional(1e5, 0.0) == 0.0, "no volume, nothing executable"
