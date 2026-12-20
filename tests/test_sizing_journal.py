"""Discretionary sizer and decision journal.

The sizer's job is to turn each audit finding into a guard that fires on a real
trade. The journal's job is to notice the backtest decaying before it costs
money. Both are tested against the specific failures they exist to prevent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from signal_or_noise import journal, sizing
from signal_or_noise.journal import Entry
from signal_or_noise.sizing import LONG, SHORT


def _bars(vol=0.03, n=400, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    px = 100 * np.exp(np.cumsum(rng.normal(drift, vol, n)))
    idx = pd.date_range("2025-01-01", periods=n, freq="1D", tz="UTC")
    return pd.DataFrame({"open": px, "high": px * 1.01, "low": px * 0.99, "close": px}, index=idx)


# --- sizing ------------------------------------------------------------------

def test_the_smaller_of_the_two_sizes_binds():
    """A tight stop on a violent asset passes the risk test and fails the
    volatility test; the volatility cap is what produced the drawdown reduction,
    so it must be allowed to bind."""
    t = sizing.size_trade("XUSDT", LONG, entry=100, stop=99.5, equity=10_000,
                          bars=_bars(vol=0.08), funding_daily=0.0, use_live=False)
    assert t.binding == "volatility target"
    assert t.notional == pytest.approx(min(t.size_by_risk, t.size_by_vol_target))
    assert t.notional < t.size_by_risk


def test_wide_stop_makes_risk_bind():
    t = sizing.size_trade("XUSDT", LONG, entry=100, stop=60, equity=10_000,
                          bars=_bars(vol=0.005), funding_daily=0.0, use_live=False)
    assert t.binding == "stop"


def test_liquidation_inside_the_stop_is_blocked():
    """The course's own worked example: 20x liquidates at 60,125 while the stop
    sits at 59,500, so the position dies before the stop protects it."""
    t = sizing.size_trade("BTCUSDT", LONG, entry=65_000, stop=59_500, leverage=20,
                          bars=_bars(), funding_daily=0.0, use_live=False)
    assert t.liquidation_inside_stop
    assert any(f.level == "block" for f in t.flags)
    assert t.liquidation == pytest.approx(65_000 * (1 - 1 / 20 + 0.005))


def test_low_leverage_keeps_liquidation_outside_the_stop():
    t = sizing.size_trade("BTCUSDT", LONG, entry=65_000, stop=59_500, leverage=2,
                          bars=_bars(), funding_daily=0.0, use_live=False)
    assert not t.liquidation_inside_stop
    assert not any(f.level == "block" for f in t.flags)


def test_suggested_max_leverage_actually_clears_the_stop():
    entry, stop = 65_000, 59_500
    lev = sizing._max_safe_leverage(entry, stop, LONG)
    t = sizing.size_trade("BTCUSDT", LONG, entry=entry, stop=stop, leverage=lev * 0.99,
                          bars=_bars(), funding_daily=0.0, use_live=False)
    assert not t.liquidation_inside_stop


def test_long_pays_positive_funding_short_receives():
    """Same convention as portfolio.backtest; an inversion here would turn the
    most expensive part of a held perp into an apparent profit."""
    long = sizing.size_trade("XUSDT", LONG, 100, 95, bars=_bars(),
                             funding_daily=0.0003, use_live=False)
    short = sizing.size_trade("XUSDT", SHORT, 100, 105, bars=_bars(),
                              funding_daily=0.0003, use_live=False)
    assert long.funding_cost > 0
    assert short.funding_cost < 0


def test_expensive_funding_is_flagged_against_the_risk_budget():
    t = sizing.size_trade("XUSDT", LONG, 100, 99, equity=10_000, hold_days=60,
                          bars=_bars(vol=0.01), funding_daily=0.002, use_live=False)
    assert t.funding_pct_of_risk > 0.25
    assert any("risk budget" in f.message for f in t.flags)


def test_reversion_thesis_is_challenged_in_a_random_walk():
    t = sizing.size_trade("XUSDT", LONG, 100, 95, thesis="grid",
                          bars=_bars(vol=0.02, seed=5), funding_daily=0.0, use_live=False)
    assert t.regime_verdict == "random walk"
    assert any("variance ratio" in f.message for f in t.flags)


def test_elliott_thesis_is_told_what_the_test_found():
    t = sizing.size_trade("XUSDT", LONG, 100, 95, thesis="elliott",
                          bars=_bars(), funding_daily=0.0, use_live=False)
    assert any("worse than random" in f.message for f in t.flags)


def test_invalid_stops_are_rejected():
    for d, entry, stop in [(LONG, 100, 105), (SHORT, 100, 95)]:
        with pytest.raises(ValueError):
            sizing.size_trade("XUSDT", d, entry, stop, bars=_bars(), use_live=False)


# --- journal -----------------------------------------------------------------

@pytest.fixture
def jpath(tmp_path):
    return tmp_path / "journal.jsonl"


def _entry(day, w, price, funding=0.0):
    return Entry(date=day, equity=10_000, conviction=0.27, gross=abs(w), net=w,
                 portfolio_vol=0.2, positions={"XUSDT": w},
                 prices={"XUSDT": price}, funding={"XUSDT": funding})


def test_same_day_rerecord_replaces(jpath):
    journal.record(_entry("2026-01-01", 0.5, 100), jpath)
    journal.record(_entry("2026-01-01", 0.7, 101), jpath)
    rows = journal.load_raw(jpath)
    assert len(rows) == 1
    assert rows[0]["positions"]["XUSDT"] == 0.7


def test_paper_returns_reconcile_by_hand(jpath):
    """A 10% move on a half-weight position is a 5% gross return, less costs."""
    journal.record(_entry("2026-01-01", 0.5, 100.0), jpath)
    journal.record(_entry("2026-01-02", 0.5, 110.0), jpath)
    r = journal.paper_returns(jpath, taker_fee=0.0, slippage=0.0)
    assert len(r) == 1
    assert r.iloc[0] == pytest.approx(0.05)


def test_paper_returns_charge_turnover(jpath):
    journal.record(_entry("2026-01-01", 0.0, 100.0), jpath)
    journal.record(_entry("2026-01-02", 0.5, 100.0), jpath)
    journal.record(_entry("2026-01-03", 0.0, 100.0), jpath)
    free = journal.paper_returns(jpath, taker_fee=0.0, slippage=0.0).sum()
    paid = journal.paper_returns(jpath, taker_fee=0.001, slippage=0.0).sum()
    assert paid < free


def test_paper_returns_charge_funding_to_longs(jpath):
    journal.record(_entry("2026-01-01", 1.0, 100.0, funding=0.001), jpath)
    journal.record(_entry("2026-01-02", 1.0, 100.0, funding=0.001), jpath)
    r = journal.paper_returns(jpath, taker_fee=0.0, slippage=0.0)
    assert r.iloc[0] == pytest.approx(-0.001)


def test_decay_report_refuses_to_estimate_on_a_short_sample(jpath):
    for i in range(5):
        journal.record(_entry(f"2026-01-0{i+1}", 0.5, 100 + i), jpath)
    out = journal.decay_report(jpath)
    assert out["status"] == "insufficient data"
    assert "noise" in out["message"]


def test_decay_report_detects_underperformance(jpath):
    """A persistently losing live record must be called out, not averaged away."""
    price = 100.0
    for i in range(120):
        journal.record(_entry(f"2026-{1 + i // 28:02d}-{1 + i % 28:02d}", 1.0, price), jpath)
        price *= 0.99
    out = journal.decay_report(jpath)
    assert out["status"] == "below expectation"
    assert out["ci_high"] < journal.EXPECTED_OOS_SHARPE
    assert "decay" in out["message"]


def test_decay_report_band_spans_the_expectation_when_consistent(jpath):
    rng = np.random.default_rng(2)
    price = 100.0
    for i in range(120):
        journal.record(_entry(f"2026-{1 + i // 28:02d}-{1 + i % 28:02d}", 1.0, price), jpath)
        price *= float(np.exp(rng.normal(0.0004, 0.02)))
    out = journal.decay_report(jpath)
    assert out["ci_low"] <= journal.EXPECTED_OOS_SHARPE <= out["ci_high"]
    assert out["status"] == "consistent"
