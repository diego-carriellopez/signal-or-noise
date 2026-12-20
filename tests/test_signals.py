"""Signal correctness, with causality as the first-class concern.

A signal that peeks is the single most common reason a crypto backtest looks
good, and it never announces itself -- the equity curve just bends upward. So
every signal is checked against a truncation test: recomputing on data through
`t` only must give the same value at `t` as computing on the full history.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from signal_or_noise import signals

IDX = pd.date_range("2021-01-01", periods=400, freq="1D", tz="UTC")


def _closes(seed=0, n=6):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {f"A{i}": 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.03, len(IDX)))) for i in range(n)},
        index=IDX,
    )


# --- causality ---------------------------------------------------------------

@pytest.mark.parametrize("fn,kw", [
    (signals.tsmom, {"lookback": 30, "scale": "sign"}),
    (signals.tsmom, {"lookback": 30, "scale": "vol"}),
    (signals.tsmom, {"lookback": 30, "scale": "zscore"}),
    (signals.xsmom, {"lookback": 30}),
])
def test_signal_uses_no_future_data(fn, kw):
    """Truncating the input must not change past signal values."""
    closes = _closes(1)
    full = fn(closes, **kw)
    for cut in (250, 300, 350):
        part = fn(closes.iloc[:cut], **kw)
        a = full.iloc[cut - 5 : cut].to_numpy(float)
        b = part.iloc[cut - 5 : cut].to_numpy(float)
        both = np.isfinite(a) & np.isfinite(b)
        assert np.allclose(a[both], b[both], atol=1e-10), f"{fn.__name__} peeked at cut={cut}"
        assert np.isfinite(a).sum() == np.isfinite(b).sum()


def test_funding_carry_is_causal():
    rng = np.random.default_rng(2)
    f = pd.DataFrame(rng.normal(0.0001, 0.0003, (len(IDX), 3)),
                     index=IDX, columns=["A0", "A1", "A2"])
    full = signals.funding_carry(f, 21)
    part = signals.funding_carry(f.iloc[:300], 21)
    a, b = full.iloc[295:300].to_numpy(), part.iloc[295:300].to_numpy()
    both = np.isfinite(a) & np.isfinite(b)
    assert np.allclose(a[both], b[both], atol=1e-10)


# --- momentum semantics ------------------------------------------------------

def test_tsmom_is_long_after_a_rise_and_short_after_a_fall():
    up = pd.DataFrame({"A0": np.linspace(100, 200, len(IDX))}, index=IDX)
    dn = pd.DataFrame({"A0": np.linspace(200, 100, len(IDX))}, index=IDX)
    assert signals.tsmom(up, 30, scale="sign").iloc[-1, 0] == 1.0
    assert signals.tsmom(dn, 30, scale="sign").iloc[-1, 0] == -1.0


def test_tsmom_vol_scaling_shrinks_the_volatile_asset():
    """Two assets, same direction, different volatility: the calmer one must get
    the larger position, or the panel is just a bet on whichever coin moves most."""
    rng = np.random.default_rng(3)
    n = len(IDX)
    calm = 100 * np.exp(np.cumsum(rng.normal(0.002, 0.005, n)))
    wild = 100 * np.exp(np.cumsum(rng.normal(0.002, 0.05, n)))
    closes = pd.DataFrame({"calm": calm, "wild": wild}, index=IDX)
    sig = signals.tsmom(closes, 30, scale="vol").iloc[-1]
    assert abs(sig["calm"]) > abs(sig["wild"])


def test_xsmom_is_dollar_neutral_and_normalised():
    closes = _closes(4, n=10)
    sig = signals.xsmom(closes, 30, quantile=0.3).dropna(how="all")
    net = sig.sum(axis=1).abs()
    gross = sig.abs().sum(axis=1)
    assert net.max() < 1e-9, "cross-sectional momentum must be dollar neutral"
    assert np.allclose(gross[gross > 0], 1.0, atol=1e-9), "gross exposure must be normalised"


def test_xsmom_needs_enough_assets():
    """With too few names a decile split is meaningless; the signal must abstain
    rather than take a concentrated bet."""
    assert signals.xsmom(_closes(5, n=3), 30).notna().sum().sum() == 0


def test_xsmom_longs_the_winner_and_shorts_the_loser():
    n = len(IDX)
    closes = pd.DataFrame({
        "up": np.linspace(100, 300, n),
        "flat1": np.full(n, 100.0),
        "flat2": np.full(n, 100.0),
        "flat3": np.full(n, 100.0),
        "down": np.linspace(300, 100, n),
    }, index=IDX)
    sig = signals.xsmom(closes, 30, quantile=0.3).iloc[-1]
    assert sig["up"] > 0 and sig["down"] < 0


# --- carry semantics ---------------------------------------------------------

def test_carry_shorts_when_funding_is_positive():
    """Positive funding means longs pay shorts, so rich funding implies a short.
    An inverted sign here would turn the most promising signal into a fake one."""
    f = pd.DataFrame(0.0005, index=IDX, columns=["A0"])
    assert signals.funding_carry(f, 21).iloc[-1, 0] < 0
    f2 = pd.DataFrame(-0.0005, index=IDX, columns=["A0"])
    assert signals.funding_carry(f2, 21).iloc[-1, 0] > 0


# --- vol targeting -----------------------------------------------------------

def test_vol_target_scales_inversely_with_volatility():
    rng = np.random.default_rng(6)
    n = len(IDX)
    calm = pd.DataFrame({"A0": 100 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))}, index=IDX)
    wild = pd.DataFrame({"A0": 100 * np.exp(np.cumsum(rng.normal(0, 0.04, n)))}, index=IDX)
    one = pd.DataFrame(1.0, index=IDX, columns=["A0"])
    a = signals.vol_target(one, calm.pct_change(fill_method=None), 0.2, 30).iloc[-1, 0]
    b = signals.vol_target(one, wild.pct_change(fill_method=None), 0.2, 30).iloc[-1, 0]
    assert a > b


def test_vol_target_respects_the_leverage_cap():
    flat = pd.DataFrame({"A0": np.full(len(IDX), 100.0) + 1e-9}, index=IDX)
    one = pd.DataFrame(1.0, index=IDX, columns=["A0"])
    out = signals.vol_target(one, flat.pct_change(fill_method=None), 0.2, 30, max_leverage=3.0)
    assert np.nanmax(out.to_numpy()) <= 3.0 + 1e-9
