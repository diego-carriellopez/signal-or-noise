"""Grid simulator validation.

The centrepiece is `test_zero_expectation_on_driftless_gbm`. A static grid on a
driftless random walk with no fees has zero expected return -- this is the
analytic result in arXiv 2506.11921. If the simulator shows a profit there, it
has a bug (almost always same-bar round trips or mark-to-market double counting),
and every downstream conclusion would be worthless. This test is the licence to
believe the strategy results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from signal_or_noise.grid import (
    Costs,
    Exposure,
    GridSpec,
    liquidation_price,
    n_grids,
    simulate,
    size_grid,
    spacing_min,
)


def _bars(prices, freq="1min"):
    """Build contiguous bars from a close-price path.

    Each bar spans from the previous close to this one, so the sequence covers
    the price range continuously. Degenerate bars (high == low) would let price
    teleport across grid levels without touching them, and the simulator would
    correctly do nothing -- a fixture artifact, not a strategy result.
    """
    p = np.asarray(prices, dtype=float)
    prev = np.concatenate([[p[0]], p[:-1]])
    return pd.DataFrame(
        {"open": prev, "high": np.maximum(prev, p), "low": np.minimum(prev, p), "close": p},
        index=pd.date_range("2024-01-01", periods=len(p), freq=freq, tz="UTC"),
    )


def _gbm(n, sigma, rng, drift=0.0, p0=100.0):
    r = rng.normal(drift, sigma, n)
    return p0 * np.exp(np.cumsum(r))


# --- doc 2's own arithmetic --------------------------------------------------

def test_reproduces_doc2_worked_example():
    """Doc 2 §5's BTC example. Their algebra is correct and we adopt it as-is;
    this pins that we implement *their* formula, so later criticism lands on the
    strategy rather than on a misreading of it."""
    s = size_grid(p_entry=65_000, p_bot=60_000, p_top=73_000,
                  p_stop=59_500, capital_total=10_000, risk_pct=0.01)
    assert s["R"] == pytest.approx(100.0)
    assert s["p_avg"] == pytest.approx(62_500.0)
    assert s["D"] == pytest.approx(0.048)
    assert s["active_ratio"] == pytest.approx(5_000 / 13_000)
    assert s["capital_active"] == pytest.approx(2_083, rel=1e-3)
    assert s["capital_total"] == pytest.approx(5_417, rel=1e-3)


def test_spacing_floor_respects_fees():
    """With a tiny ATR the fee floor binds: 4 x round-trip at 0.02% maker."""
    assert spacing_min(p_avg=60_000, atr=1.0, maker_fee=0.0002) == pytest.approx(0.0016)
    # With a large ATR the volatility term takes over.
    assert spacing_min(p_avg=60_000, atr=800.0, maker_fee=0.0002) == pytest.approx(0.2 * 800 / 60_000)
    assert n_grids(60_000, 73_000, 62_500, 800.0, 0.0002) > 2


# --- the null ----------------------------------------------------------------

@pytest.mark.parametrize("sigma", [0.001, 0.003])
def test_zero_expectation_on_driftless_gbm(sigma):
    """No drift, no fees => mean P&L indistinguishable from zero.

    This is the arXiv 2506.11921 result and the strongest check available: a
    simulator that manufactures edge out of oscillation will fail it loudly.
    """
    rng = np.random.default_rng(42)
    pnls = []
    for _ in range(300):
        px = _gbm(3000, sigma, rng)
        spec = GridSpec(p_entry=100.0, p_bot=100 * 0.90, p_top=100 * 1.10,
                        p_stop=0.0, capital_total=10_000.0, n_levels=30)
        pnls.append(simulate(_bars(px), spec, Costs(0.0, 0.0, 0.0)).pnl)

    pnls = np.array(pnls)
    se = pnls.std(ddof=1) / np.sqrt(len(pnls))
    t = pnls.mean() / se
    assert abs(t) < 3.0, f"mean P&L {pnls.mean():.2f} is {t:.1f} SE from zero -- simulator has edge it should not"


def test_fees_make_expectation_strictly_negative():
    """Same experiment with realistic maker fees must lose on average."""
    rng = np.random.default_rng(7)
    free, paid = [], []
    for _ in range(200):
        px = _gbm(3000, 0.002, rng)
        spec = GridSpec(100.0, 90.0, 110.0, 0.0, 10_000.0, 30)
        free.append(simulate(_bars(px), spec, Costs(0.0, 0.0, 0.0)).pnl)
        paid.append(simulate(_bars(px), spec, Costs(0.0002, 0.0005, 0.0)).pnl)
    assert np.mean(paid) < np.mean(free)
    assert np.mean(paid) < 0


# --- invariants --------------------------------------------------------------

def test_no_same_bar_round_trips():
    """A single bar spanning the whole grid must not book buy-then-sell profit.
    Allowing it is the classic way a grid backtest invents money."""
    px = [100.0, 100.0, 80.0, 120.0, 100.0]  # one bar sweeps the entire range
    spec = GridSpec(100.0, 90.0, 110.0, 0.0, 10_000.0, 20)
    r = simulate(_bars(px), spec, Costs(0.0, 0.0, 0.0))
    assert r.n_sells <= r.n_buys


def test_stop_is_checked_before_fills():
    """A bar that gaps through the stop must exit, not harvest the grid first."""
    px = [100.0, 99.0, 50.0]
    spec = GridSpec(100.0, 90.0, 110.0, p_stop=95.0, capital_total=10_000.0, n_levels=20)
    r = simulate(_bars(px), spec, Costs(0.0, 0.0, 0.0))
    assert r.exit_reason == "stop"
    assert r.exit_price <= 95.0, "gap must fill below the stop, not at it"


def test_prestocked_carries_more_risk_than_cash_only():
    """Doc 2 says the upper zone 'generates no additional risk'. Under the
    exposure model real exchange bots use, a straight decline proves otherwise."""
    px = np.linspace(100.0, 91.0, 500)
    common = dict(p_entry=100.0, p_bot=90.0, p_top=110.0, p_stop=0.0,
                  capital_total=10_000.0, n_levels=30)
    a = simulate(_bars(px), GridSpec(**common, exposure=Exposure.CASH_ONLY), Costs(0, 0, 0))
    b = simulate(_bars(px), GridSpec(**common, exposure=Exposure.PRESTOCKED), Costs(0, 0, 0))
    assert b.max_inventory_value > a.max_inventory_value
    assert b.pnl < a.pnl


def test_cash_only_cannot_profit_from_a_move_it_never_joined():
    """Doc 2 §3: 'if price leaves straight into wave 3 you still surf it.'
    Read literally (sell only what you bought), an immediate rally fills nothing,
    so there is nothing to sell and the P&L is zero. The claim is false."""
    px = np.linspace(100.0, 109.0, 300)  # never trades below the entry
    spec = GridSpec(100.0, 90.0, 110.0, 0.0, 10_000.0, 30, Exposure.CASH_ONLY)
    r = simulate(_bars(px), spec, Costs(0, 0, 0))
    assert r.n_buys == 0
    assert r.pnl == pytest.approx(0.0)


def test_equity_accounting_is_consistent():
    rng = np.random.default_rng(1)
    px = _gbm(2000, 0.002, rng)
    spec = GridSpec(100.0, 90.0, 110.0, 0.0, 10_000.0, 25)
    r = simulate(_bars(px), spec, Costs(0.0002, 0.0005, 0.0))
    assert r.pnl == pytest.approx(r.realised + r.inventory_pnl, rel=1e-9)
    assert r.max_drawdown >= 0
    assert r.fees > 0


# --- the leverage claim ------------------------------------------------------

def test_leverage_moves_liquidation_inside_the_stop():
    """Doc 2 §9: 'leverage doesn't matter, only position size'.

    At 20x on the document's own BTC example the liquidation price sits above
    the stop, so the position dies before the risk model's worst case is ever
    reached. The claim is false as written for perps."""
    entry, stop = 65_000.0, 59_500.0
    assert liquidation_price(entry, 1.0) < stop
    assert liquidation_price(entry, 5.0) < stop
    assert liquidation_price(entry, 20.0) > stop
