"""Universe construction: the filters must not quietly delete the market.

A selection bug is the most dangerous kind here because it produces a complete,
plausible-looking result set. The panel still backtests, the benchmarks still
print, and nothing warns you that the three largest assets are missing and the
"BTC buy-and-hold" row is actually an altcoin basket.
"""

from __future__ import annotations

import pytest

from signal_or_noise import universe


def test_major_perps_survive_the_filters():
    """Regression: an earlier filter stripped the USDT suffix and then matched
    BTC/ETH/BNB against the remainder -- i.e. against the *base* asset -- and so
    removed the three biggest coins from every panel."""
    syms = universe.usdt_perps()
    for major in ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT"):
        assert major in syms, f"{major} was filtered out of the universe"


def test_non_usdt_quotes_are_excluded():
    syms = set(universe.usdt_perps())
    for other in ("BTCUSDC", "ETHBUSD", "BTCUSD_PERP"):
        assert other not in syms


def test_dated_contracts_are_excluded():
    """Quarterly futures duplicate an underlying already in the panel."""
    assert all("_" not in s for s in universe.usdt_perps())


def test_delisted_symbols_are_retained():
    """Survivorship: coins that died must still be reachable, or momentum
    measured on the panel is measured on winners only."""
    syms = set(universe.usdt_perps())
    dead = [s for s in ("LUNAUSDT", "SRMUSDT", "FTTUSDT") if s in syms]
    assert dead, "no known delisted symbols present; survivorship bias is back"


def test_selection_is_point_in_time(monkeypatch):
    """`select_at` must never consult data after the given date."""
    import numpy as np
    import pandas as pd

    idx = pd.date_range("2021-01-01", periods=200, freq="1D", tz="UTC")
    # B is illiquid early and enormous later; asking as of day 60 must not see it.
    bars = {
        "A": pd.DataFrame({"quote_volume": np.full(200, 1e9), "close": 1.0}, index=idx),
        "B": pd.DataFrame(
            {"quote_volume": np.where(np.arange(200) < 100, 1.0, 1e12), "close": 1.0},
            index=idx,
        ),
    }
    panel = universe.Panel(["A", "B"], {"A": "2021-01", "B": "2021-01"}, bars)
    early = universe.select_at(panel, idx[60], top_n=1)
    late = universe.select_at(panel, idx[199], top_n=1)
    assert early == ["A"], f"selection peeked at future liquidity: {early}"
    assert late == ["B"]
