"""The textbook indicators, and the grid built from one viral prompt.

These are implemented to be *measured*, not to be good, so the tests check
they are the standard definitions rather than something tuned. A wrong RSI
would make section 25's result an artefact of this file instead of a finding
about the prompt.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
PANEL = ROOT / "data" / "_universe" / "panel_1d.pkl"

from signal_or_noise import indicators


@pytest.fixture(scope="module")
def closes():
    if not PANEL.exists():
        pytest.skip("panel not cached")
    return pickle.loads(PANEL.read_bytes()).closes()


def test_rsi_pins_at_the_ends_it_is_defined_to_pin_at():
    """A series that only rises is RSI 100; only falls is RSI 0."""
    up = pd.DataFrame({"X": np.arange(1.0, 101.0)})
    down = pd.DataFrame({"X": np.arange(100.0, 0.0, -1.0)})
    assert indicators.rsi(up, 14).iloc[-1, 0] == pytest.approx(100.0)
    assert indicators.rsi(down, 14).iloc[-1, 0] == pytest.approx(0.0)
    # And a real series stays inside the band it is defined on.
    r = indicators.rsi(pd.DataFrame({"X": np.cumsum(
        np.random.default_rng(0).normal(0, 1, 500)) + 100.0}), 14).dropna()
    assert float(r.min().iloc[0]) >= 0.0 and float(r.max().iloc[0]) <= 100.0


def test_the_two_readings_of_each_indicator_are_exact_opposites():
    """Both readings are defensible in print, which is itself the point.

    A framework that can justify buying an oversold RSI *and* buying a strong
    one has not constrained anything, and section 25 counts both because an
    analyst picking between them has made a choice nobody logged.
    """
    rng = np.random.default_rng(1)
    px = pd.DataFrame({"X": np.cumsum(rng.normal(0, 1, 800)) + 500.0})
    a = indicators.rsi_reversion(px, 14)
    b = indicators.rsi_trend(px, 14)
    pd.testing.assert_frame_equal(a.dropna(), -b.dropna())
    c = indicators.bollinger_reversion(px, 20, 2.0)
    d = indicators.bollinger_breakout(px, 20, 2.0)
    pd.testing.assert_frame_equal(c.dropna(), -d.dropna())


def test_no_indicator_looks_ahead(closes):
    """Each weight must depend only on bars up to and including its own.

    Truncating the series must not change any value that survives, or the
    backtest in section 25 is reading the future and its negative result would
    be understating how negative.
    """
    cut = 1800
    for name in ("ma_cross", "rsi_reversion", "macd_cross",
                 "bollinger_reversion", "donchian_breakout"):
        f = getattr(indicators, name)
        full = f(closes).iloc[:cut]
        part = f(closes.iloc[:cut])
        pd.testing.assert_frame_equal(full, part, check_freq=False)


def test_the_declared_grid_is_the_size_section_25_charges_for():
    """54 rules, declared before anything ran. The count is the finding."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import prompt_agents

    grid = prompt_agents.build_grid()
    assert len(grid) == 54, len(grid)
    assert len(set(grid)) == 54, "duplicate rule names collapse the count"
    # Every family the prompt names is present, and both directions where the
    # indicator admits two readings.
    for stem, n in [("ma_cross", 12), ("rsi_reversion", 9), ("rsi_trend", 9),
                    ("macd_cross", 3), ("bb_reversion", 9),
                    ("bb_breakout", 9), ("donchian", 3)]:
        got = sum(1 for k in grid if k.startswith(stem))
        assert got == n, (stem, got, n)


def test_late_binding_did_not_collapse_the_grid(closes):
    """Every lambda in the grid closes over its own parameters.

    A loop that builds lambdas without default arguments gives 54 names that
    all call the last parameter set -- the grid would still have 54 entries,
    every test above would still pass, and section 25 would be reporting one
    rule 54 times.
    """
    sys.path.insert(0, str(ROOT / "scripts"))
    import prompt_agents

    px = closes.iloc[:900]
    sigs = {}
    for name, make in prompt_agents.build_grid().items():
        s = make(px)
        sigs[name] = tuple(np.nan_to_num(s.to_numpy().ravel()[::97]).round(6))
    assert len(set(sigs.values())) > 40, (
        f"only {len(set(sigs.values()))} distinct signals from 54 rules")
