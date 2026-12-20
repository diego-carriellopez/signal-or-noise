"""Tests for the microstructure scope.

The decomposition drove a STOP decision, so the arithmetic behind it has to be
pinned: a sign error in `side` would have inverted the verdict, and a tick
estimate that is wrong by a factor silently turns a tick floor into an
apparent opportunity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from signal_or_noise import micro


def book(prices, makers, qty=None, step_ms=1000):
    """A synthetic aggTrades frame: `makers` is is_buyer_maker per print."""
    n = len(prices)
    return pd.DataFrame({
        "agg_trade_id": range(n),
        "price": prices,
        "quantity": qty if qty is not None else [1.0] * n,
        "first_trade_id": range(n),
        "last_trade_id": range(n),
        "transact_time": [1_700_000_000_000 + i * step_ms for i in range(n)],
        "is_buyer_maker": ["true" if m else "false" for m in makers],
    })


def test_touch_assigns_bid_and_ask_from_the_maker_flag():
    df = book([100.0, 99.0], [False, True])     # ask print, then bid print
    t = micro.touch(df)
    assert t["ask"][1] == 100.0
    assert t["bid"][1] == 99.0
    assert t["mid"][1] == pytest.approx(99.5)


def test_maker_sells_at_the_ask_and_buys_at_the_bid():
    """The sign convention. Inverting it would flip every verdict."""
    df = book([100.0, 99.0], [False, True])
    t = micro.touch(df)
    assert t["side"][0] == +1.0        # print at ask -> the maker SOLD
    assert t["side"][1] == -1.0        # print at bid -> the maker BOUGHT


def test_effective_half_spread_is_positive_in_a_still_market():
    """Quoting both sides of a mid that never moves earns the half-spread."""
    df = book([100.0, 99.0] * 40, [False, True] * 40)
    d = micro.decompose(df, horizon_s=1)
    assert d["eff"].mean() > 0
    assert d["adv"].mean() == pytest.approx(0.0, abs=1e-9)
    assert d["real"].mean() == pytest.approx(d["eff"].mean())


def test_a_pure_trend_is_not_adverse_selection():
    """A drifting mid costs a two-sided maker nothing on average.

    It is adverse on the side being lifted and favourable on the other, and the
    two cancel. Getting this backwards would mean reading ordinary volatility
    as toxicity, which is how a market-making study talks itself into an edge.
    """
    px, mk = [], []
    for i in range(60):
        px += [100.0 + i * 0.1, 99.9 + i * 0.1]
        mk += [False, True]
    d = micro.decompose(book(px, mk, step_ms=100), horizon_s=1)
    assert d["adv"].mean() == pytest.approx(0.0, abs=0.5)


def test_informed_flow_is_adverse_selection():
    """When the mid follows the AGGRESSOR, the maker is picked off on both sides.

    This is the real thing: buys predict up-moves and sells predict down-moves,
    so whichever side gets hit is the wrong one to have been resting on.
    """
    rng = np.random.default_rng(7)
    level, half, delta = 100.0, 0.05, 0.02
    px, mk, = [], []
    for _ in range(600):
        d = 1 if rng.random() < 0.5 else -1
        if d > 0:
            px.append(level + half); mk.append(False)   # lifted the ask
        else:
            px.append(level - half); mk.append(True)    # hit the bid
        level += d * delta                               # price follows the flow
    dec = micro.decompose(book(px, mk, step_ms=100), horizon_s=1)
    assert dec["adv"].mean() > 0
    assert dec["real"].mean() < dec["eff"].mean()


def test_realized_is_effective_minus_adverse_selection():
    rng = np.random.default_rng(0)
    px = 100 + np.cumsum(rng.normal(0, 0.05, 400))
    mk = rng.random(400) < 0.5
    d = micro.decompose(book(px.tolist(), mk.tolist()), horizon_s=2)
    assert np.allclose(d["real"], d["eff"] - d["adv"])


def test_tick_size_recovers_the_increment():
    px = np.round(100 + np.arange(200) * 0.05, 10)
    assert micro.tick_size(px) == pytest.approx(0.05)


def test_tick_size_is_not_fooled_by_gaps():
    """Occasional jumps must not inflate the estimated tick."""
    px = np.round(np.concatenate([100 + np.arange(100) * 0.01,
                                  200 + np.arange(5) * 0.01]), 10)
    assert micro.tick_size(px) == pytest.approx(0.01)


def test_one_tick_book_is_reported_as_one_tick():
    """The float-rounding guard: exact multiples must not read as 1.0000001."""
    df = book([100.01, 100.00] * 50, [False, True] * 50)
    d = micro.summarise("TEST", "2026-01-01", df)
    assert d.tick == pytest.approx(0.01)
    assert d.spread_ticks == pytest.approx(1.0)
    assert d.share_one_tick == pytest.approx(1.0)


def test_by_size_buckets_are_ordered_by_notional():
    rng = np.random.default_rng(1)
    n = 500
    px = (100 + np.cumsum(rng.normal(0, 0.02, n))).tolist()
    mk = (rng.random(n) < 0.5).tolist()
    qty = rng.lognormal(0, 2, n).tolist()
    d = micro.decompose(book(px, mk, qty=qty), horizon_s=2)
    b = micro.by_size(d)
    assert b["median_usd"].is_monotonic_increasing
    assert np.allclose(b["net"], b["real"] - micro.MAKER_FEE_BP)


def test_fees_are_the_published_vip0_schedule():
    assert micro.MAKER_FEE_BP == 2.0
    assert micro.TAKER_FEE_BP == 5.0


# --- Regressions from the adversarial review of 2026-12-18 -------------------
# Three errors were found in the analysis these functions supported. Each is
# pinned here so it cannot come back quietly.


def test_effective_half_spread_is_a_tautology():
    """`eff` IS the reconstructed half-spread, identically. It measures nothing.

    The touch is built from the prints, so on a print at the ask the ask IS
    that price and side*(p-m) collapses to (ask-bid)/2. This was reported in
    FINDINGS as though it were a measurement of what makers capture. It is
    not, it can never be negative, and the docstring must keep saying so.
    """
    rng = np.random.default_rng(0)
    n = 400
    px = (100 + np.cumsum(rng.normal(0, 0.05, n))).round(2)
    mk = rng.random(n) < 0.5
    df = book(px.tolist(), mk.tolist())
    t = micro.touch(df)
    ok = t["valid"]
    eff = (t["side"] * (t["price"] - t["mid"]))[ok]
    half = ((t["ask"] - t["bid"]) / 2)[ok]
    assert np.allclose(eff, half, atol=1e-12)
    assert (eff >= 0).all()          # cannot be negative, by construction
    assert "TAUTOLOGY" in micro.__doc__


def test_valid_filter_is_a_one_sided_censor_and_reports_its_rate():
    """Dropping ask < bid removes exactly the unfavourable fills."""
    df = book([100.0, 99.0] * 40, [False, True] * 40)
    t = micro.touch(df)
    assert "censored" in t
    assert 0.0 <= t["censored"] <= 1.0


def test_equal_weighting_can_reverse_the_sign_of_a_day():
    """A few huge fills decide the P&L; thousands of tiny ones decide the mean.

    Measured on real ATOM data: the equal-weighted mean read +1.2bp while the
    notional-weighted mean read -2.9bp. FINDINGS reported the first as though
    it described money. It does not -- the profitable buckets held 3% of the
    dollar volume.

    Tested on a hand-built decomposition rather than a synthetic order book,
    because the claim is about the WEIGHTING, and routing it through a
    simulated book only tests whether the simulation was built correctly.
    """
    d = pd.DataFrame({
        # 1,000 small fills each keeping +1bp
        "real": [1.0] * 1000 + [-5.0] * 20,
        "adv": [0.0] * 1020,
        "eff": [1.0] * 1000 + [-5.0] * 20,
        # ...against 20 large ones losing 5bp on 100x the size
        "notional": [1.0] * 1000 + [1000.0] * 20,
    })
    eq = d["real"].mean()
    usd = np.average(d["real"], weights=d["notional"])
    assert eq > 0 > usd, "the two weightings must disagree in SIGN here"
    p = micro.day_pnl(d, maker_fee_bp=0.0)
    assert p["real_eq"] == pytest.approx(eq)
    assert p["real_usd"] == pytest.approx(usd)
    # the dollar P&L must follow the notional-weighted figure
    assert p["pnl_usd"] < 0
    assert np.sign(p["pnl_usd"]) == np.sign(p["net_usd"])


def test_by_size_reports_both_weightings():
    rng = np.random.default_rng(3)
    n = 600
    px = (100 + np.cumsum(rng.normal(0, 0.02, n))).tolist()
    mk = (rng.random(n) < 0.5).tolist()
    qty = rng.lognormal(0, 2, n).tolist()
    d = micro.decompose(book(px, mk, qty=qty, step_ms=100), horizon_s=1)
    b = micro.by_size(d)
    for col in ("real", "real_usd", "net", "net_usd", "pnl_usd", "usd"):
        assert col in b.columns
    assert np.allclose(b["net_usd"], b["real_usd"] - micro.MAKER_FEE_BP)
