"""Backtest engine correctness.

Three failure modes here are silent -- they produce plausible numbers rather than
errors -- so each gets a dedicated test:

  * the lag (trading the return you are predicting)
  * the funding sign (inverting the largest cost into a profit)
  * cost accounting (fees that do not actually reduce returns)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from signal_or_noise import signals
from signal_or_noise.portfolio import Costs, backtest, daily_funding, mask_to_universe

IDX = pd.date_range("2021-01-01", periods=600, freq="1D", tz="UTC")


def _closes(seed=0, n_assets=4, drift=0.0):
    rng = np.random.default_rng(seed)
    out = {}
    for i in range(n_assets):
        r = rng.normal(drift, 0.02, len(IDX))
        out[f"A{i}"] = 100 * np.exp(np.cumsum(r))
    return pd.DataFrame(out, index=IDX)


def _flat(closes, w=1.0):
    return pd.DataFrame(w, index=closes.index, columns=closes.columns)


# --- the lag -----------------------------------------------------------------

def test_engine_applies_exactly_one_lag():
    """An oracle signal equal to the sign of the *next* return must still be
    profitable (it is genuine look-ahead), while the same signal shifted back by
    one -- i.e. sign of the current return, knowable only at the close -- must
    not be. This brackets the lag from both sides: a missing lag would make the
    second case profitable, a double lag would kill the first."""
    closes = _closes(1, n_assets=1)
    rets = closes.pct_change(fill_method=None)

    oracle = np.sign(rets.shift(-1)).fillna(0.0)         # sees the future
    lagged = np.sign(rets).fillna(0.0)                   # sees only the present

    free = Costs(0.0, 0.0, apply_funding=False)
    a = backtest(oracle, closes, costs=free).returns.sum()
    b = backtest(lagged, closes, costs=free).returns.sum()

    assert a > 0.5, "look-ahead signal should print money; lag may be doubled"
    assert b < a / 2, "a present-only signal should not match an oracle; lag may be missing"


def test_lagging_a_signal_cannot_improve_it():
    """Generic leak detector: delaying information must not help. If it does,
    the engine is reading the signal at the wrong time."""
    closes = _closes(2, n_assets=3, drift=0.001)
    sig = signals.tsmom(closes, lookback=20, scale="sign")
    free = Costs(0.0, 0.0, apply_funding=False)
    base = backtest(sig, closes, costs=free).returns.sum()
    delayed = backtest(sig.shift(3), closes, costs=free).returns.sum()
    assert delayed <= base + 0.15 * abs(base) + 0.05


# --- funding sign ------------------------------------------------------------

def test_long_pays_positive_funding():
    """The sign that decides whether carry is a real strategy or a fake one.
    Longs pay positive funding, so a long position under positive funding must
    lose exactly the funding amount when prices are flat."""
    closes = pd.DataFrame(100.0, index=IDX, columns=["A0"])
    funding = pd.DataFrame(0.0003, index=IDX, columns=["A0"])   # +3bp/day
    r = backtest(_flat(closes), closes, funding=funding,
                 costs=Costs(0.0, 0.0, apply_funding=True))
    assert r.funding_cost.iloc[1:].mean() == pytest.approx(0.0003, rel=1e-6)
    assert r.returns.iloc[1:].mean() < 0


def test_short_receives_positive_funding():
    closes = pd.DataFrame(100.0, index=IDX, columns=["A0"])
    funding = pd.DataFrame(0.0003, index=IDX, columns=["A0"])
    r = backtest(_flat(closes, -1.0), closes, funding=funding,
                 costs=Costs(0.0, 0.0, apply_funding=True))
    assert r.returns.iloc[1:].mean() > 0, "a short must earn positive funding"


def test_daily_funding_sums_settlements():
    """Three 8h settlements a day are summed, not averaged. Averaging would
    understate the dominant cost of a held perp by 3x."""
    idx8 = pd.date_range("2021-01-01", periods=90, freq="8h", tz="UTC")
    f = pd.DataFrame(0.0001, index=idx8, columns=["A0"])
    daily = daily_funding(f, pd.date_range("2021-01-01", periods=30, freq="1D", tz="UTC"))
    assert daily["A0"].iloc[0] == pytest.approx(0.0003)


# --- costs -------------------------------------------------------------------

def test_returns_fall_monotonically_with_fees():
    closes = _closes(3, n_assets=4)
    sig = signals.tsmom(closes, lookback=10, scale="sign")
    prev = None
    for fee in (0.0, 0.0002, 0.0005, 0.002):
        tot = backtest(sig, closes, costs=Costs(fee, 0.0, False)).returns.sum()
        if prev is not None:
            assert tot <= prev + 1e-12, f"raising fees to {fee} did not reduce returns"
        prev = tot


def test_turnover_is_charged_on_position_change_only():
    """A constant position trades once at inception and never again."""
    closes = _closes(4, n_assets=2)
    r = backtest(_flat(closes, 0.5), closes, costs=Costs(0.001, 0.0, False))
    assert r.turnover.iloc[0] > 0
    assert r.turnover.iloc[2:].sum() == pytest.approx(0.0, abs=1e-12)


def test_gross_exposure_cap_binds():
    closes = _closes(5, n_assets=4)
    r = backtest(_flat(closes, 1.0), closes, costs=Costs(0, 0, False), max_gross=1.0)
    assert r.positions.abs().sum(axis=1).max() <= 1.0 + 1e-9


# --- universe masking --------------------------------------------------------

def test_mask_blocks_trading_outside_the_universe():
    """Holding a coin before it was liquid is where impossible crypto returns
    come from -- the largest percentage moves happen exactly there."""
    closes = _closes(6, n_assets=3)
    sig = _flat(closes, 1.0)
    member = pd.DataFrame(False, index=closes.index, columns=closes.columns)
    member.iloc[300:, 0] = True
    masked = mask_to_universe(sig, member)
    assert masked.iloc[:300].abs().to_numpy().sum() == 0
    assert masked.iloc[300:, 0].sum() > 0


# --- volatility targeting ----------------------------------------------------

def test_vol_targeting_stabilises_realised_volatility():
    """Its entire purpose: the spread of realised volatility must shrink."""
    rng = np.random.default_rng(7)
    n = len(IDX)
    # Volatility regime shift: calm, then violent.
    vol = np.where(np.arange(n) < n // 2, 0.005, 0.05)
    r = rng.normal(0, vol)
    closes = pd.DataFrame({"A0": 100 * np.exp(np.cumsum(r))}, index=IDX)
    rets = closes.pct_change(fill_method=None)

    plain = backtest(_flat(closes), closes, costs=Costs(0, 0, False)).returns
    scaled = backtest(signals.vol_target(_flat(closes), rets, 0.2, 20),
                      closes, costs=Costs(0, 0, False)).returns

    a = plain.rolling(30).std().dropna()
    b = scaled.rolling(30).std().dropna()
    assert b.std() / b.mean() < a.std() / a.mean(), "vol targeting did not stabilise vol"
