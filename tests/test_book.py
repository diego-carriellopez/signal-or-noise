"""The decision engine.

`test_book_matches_backtest_positions` is the centrepiece. If the live book were
computed by different code than the backtest, every number the dashboard shows
would be unvalidated -- the audit would describe one strategy and the tool would
trade another, and nothing would announce the divergence. So the test replays a
historical date through the live engine and requires the positions to match what
`portfolio.backtest` held on that date, to floating-point tolerance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from signal_or_noise import book, portfolio, signals, universe
from signal_or_noise.book import Evidence


def _panel(n_assets=8, n_days=500, seed=0):
    """A synthetic Panel with the same shape as the real one."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n_days, freq="1D", tz="UTC")
    bars, first = {}, {}
    for i in range(n_assets):
        px = 100 * np.exp(np.cumsum(rng.normal(0.0008, 0.03, n_days)))
        bars[f"A{i}USDT"] = pd.DataFrame(
            {"open": px, "high": px * 1.01, "low": px * 0.99, "close": px,
             "volume": 1e6, "quote_volume": 1e9 * (i + 1), "count": 1000},
            index=idx,
        )
        first[f"A{i}USDT"] = "2024-01"
    return universe.Panel(sorted(bars), first, bars)


# --- the parity test ---------------------------------------------------------

def test_book_matches_backtest_positions():
    """The live engine and the backtest must agree on the same date."""
    panel = _panel()
    ev = Evidence()
    # Not the final bar: the backtest's `positions` are already lagged, so
    # recovering the weight *decided* on a date needs that date to have a
    # successor to have been held into.
    asof = panel.closes().index[-5]

    # What the tool would show, at full conviction so the haircut does not mask
    # a genuine mismatch.
    b = book.build_book(panel, equity=10_000, asof=asof, top_n=8,
                        conviction=1.0, use_live=False)
    tool = {p.symbol: p.raw_weight for p in b.positions}

    # What the backtest held on that date, via the documented code path.
    closes = panel.closes()
    rets = closes.pct_change(fill_method=None)
    sig = signals.vol_target(
        signals.tsmom(closes, ev.lookback, ev.vol_window, scale="vol"),
        rets, ev.target_vol, ev.vol_window,
    )
    res = portfolio.backtest(sig, closes, costs=portfolio.Costs(0, 0, False))
    # `positions` is already lagged by the engine, so the weights decided on
    # `asof` are the ones the engine holds on the following bar.
    held = res.positions.shift(-1).loc[asof]

    assert tool, "book produced no positions; the test would be vacuous"
    for sym, w in tool.items():
        assert w == pytest.approx(float(held.get(sym, 0.0)), abs=1e-9), (
            f"{sym}: tool {w:.10f} vs backtest {held.get(sym, 0.0):.10f}"
        )


def test_serialised_evidence_carries_the_derived_values():
    """`asdict` skips properties, so conviction and verdict must be added
    explicitly -- otherwise the dashboard's evidence line renders blank and the
    user sees a size with no stated justification."""
    panel = _panel()
    d = book.build_book(panel, asof=panel.closes().index[-1], use_live=False).as_dict()
    assert "verdict" in d["evidence"]
    assert "conviction" in d["evidence"]
    assert d["evidence"]["verdict"] == "unproven"
    assert d["evidence"]["conviction"] == pytest.approx(Evidence().conviction)


def test_book_uses_only_data_up_to_asof():
    """Recomputing on a truncated panel must give the same book for that date."""
    panel = _panel()
    closes = panel.closes()
    asof = closes.index[-60]

    full = book.build_book(panel, asof=asof, top_n=8, conviction=1.0, use_live=False)

    truncated = {s: d.loc[d.index <= asof].copy() for s, d in panel.bars.items()}
    part = book.build_book(universe.Panel(panel.symbols, panel.first_month, truncated),
                           asof=asof, top_n=8, conviction=1.0, use_live=False)

    a = {p.symbol: p.raw_weight for p in full.positions}
    b = {p.symbol: p.raw_weight for p in part.positions}
    assert a.keys() == b.keys()
    for k in a:
        assert a[k] == pytest.approx(b[k], abs=1e-12), f"{k} changed when future data was removed"


# --- the conviction haircut --------------------------------------------------

def test_conviction_derives_from_the_evidence():
    """The published numbers must produce a substantially reduced size, and the
    formula must react to both inputs."""
    ev = Evidence()
    assert 0.20 < ev.conviction < 0.35, f"unexpected conviction {ev.conviction:.3f}"
    assert ev.verdict == "unproven"

    # A strategy that cleared both bars earns full-ish size.
    strong = Evidence(dsr=0.99, spa_p=0.01)
    assert strong.conviction > 0.9
    assert strong.verdict == "supported"

    # A coin-flip DSR earns nothing, whatever the SPA says.
    assert Evidence(dsr=0.5, spa_p=0.001).conviction == 0.0


def test_conviction_scales_every_position_and_never_inverts():
    panel = _panel()
    asof = panel.closes().index[-1]
    full = book.build_book(panel, asof=asof, conviction=1.0, use_live=False)
    half = book.build_book(panel, asof=asof, conviction=0.5, use_live=False)

    a = {p.symbol: p.weight for p in full.positions}
    b = {p.symbol: p.weight for p in half.positions}
    assert any(abs(v) > 0 for v in a.values()), "fixture produced an empty book"
    for k, v in a.items():
        assert b[k] == pytest.approx(v * 0.5, abs=1e-12)
        assert np.sign(b[k]) == np.sign(v), "haircut flipped a position"
        assert abs(b[k]) <= abs(v) + 1e-12, "haircut increased a position"


def test_raising_conviction_above_the_evidence_warns():
    panel = _panel()
    asof = panel.closes().index[-1]
    b = book.build_book(panel, asof=asof, conviction=1.0, use_live=False)
    assert any("exceeds" in w for w in b.warnings), "no warning when overriding the evidence"

    d = book.build_book(panel, asof=asof, use_live=False)   # default = evidence
    assert not any("exceeds" in w for w in d.warnings)


# --- book mechanics ----------------------------------------------------------

def test_gross_exposure_is_capped_like_the_backtest():
    panel = _panel()
    asof = panel.closes().index[-1]
    b = book.build_book(panel, asof=asof, conviction=1.0, use_live=False)
    assert b.gross <= 1.0 + 1e-9


def test_portfolio_vol_accounts_for_correlation():
    """Summing individual vols would overstate a correlated crypto book badly."""
    idx = pd.date_range("2025-01-01", periods=200, freq="1D", tz="UTC")
    rng = np.random.default_rng(3)
    common = rng.normal(0, 0.02, 200)
    rets = pd.DataFrame({"X": common, "Y": -common}, index=idx)   # perfectly offsetting
    v = book._portfolio_vol(rets, {"X": 0.5, "Y": 0.5})
    assert v == pytest.approx(0.0, abs=1e-9), "hedged book should show ~zero vol"


def test_empty_universe_returns_an_empty_book_with_a_reason():
    panel = _panel(n_days=40)     # too short for a 30d lookback plus 30d vol
    b = book.build_book(panel, asof=panel.closes().index[-1], use_live=False)
    assert b.positions == []
    assert b.warnings


def test_regime_panel_reads_a_random_walk_as_such():
    rng = np.random.default_rng(11)
    n = 2000
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    idx = pd.date_range("2022-01-01", periods=n, freq="4h", tz="UTC")
    bars = pd.DataFrame({"open": px, "high": px, "low": px, "close": px}, index=idx)
    out = book.regime_panel("TESTUSDT", "4h", use_live=False, bars=bars)
    assert out["verdict"] == "random walk"
    assert out["rows"] and all(abs(r["z"]) < 3 for r in out["rows"])
