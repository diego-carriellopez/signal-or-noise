"""The agent-count curve, and the two things that could make it dishonest.

The first is the extrapolation. Redundancy is measured on 54 rules and the
curve is drawn out to 960 proposals, so the page draws both edges -- the
measured discount and no discount at all -- and these tests require the band
to keep that order and the page to keep quoting both.

The second is the direction of the charity. Crediting the agents with overlap
LOWERS the bar they have to clear. If that ever inverted, the chart would be
overstating its own case while looking identical, so it is asserted rather
than trusted.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import agent_count as AC                                   # noqa: E402
from signal_or_noise import verify                                # noqa: E402

PAGE = ROOT / "docs" / "agent-count.html"
DATA = ROOT / "docs" / "agent-count.json"


@pytest.fixture(scope="module")
def built():
    if not DATA.exists():
        pytest.skip("docs/agent-count.json not built")
    return json.loads(DATA.read_text())


def _rets(n_cols, rho, n=800, seed=0):
    """Columns sharing a common factor with correlation `rho`."""
    rng = np.random.default_rng(seed)
    common = rng.standard_normal(n)
    cols = {f"s{i}": np.sqrt(rho) * common
                     + np.sqrt(1 - rho) * rng.standard_normal(n)
            for i in range(n_cols)}
    return pd.DataFrame(cols)


def test_redundancy_is_measured_not_assumed():
    """Independent candidates are k trials; identical ones are one.

    The near-collinear case lands near two rather than one: Li & Ji add the
    fractional part of every eigenvalue, and a dominant eigenvalue of 11.99
    contributes 1 + 0.99. That is the estimator's behaviour, not a bug, and
    it errs towards counting MORE trials -- the conservative direction.
    """
    indep = AC.measure_redundancy(_rets(12, 0.0), ks=(4, 12), draws=8)
    assert indep.loc[12, "meff"] > 10, indep

    near = AC.measure_redundancy(_rets(12, 0.999), ks=(12,), draws=1)
    assert near.loc[12, "meff"] < 2.5, near

    identical = pd.DataFrame({f"s{i}": _rets(1, 0.0)["s0"] for i in range(12)})
    assert AC.measure_redundancy(identical, ks=(12,), draws=1
                                 ).loc[12, "meff"] == pytest.approx(1.0)

    # and never more independence than there are candidates
    for df in (indep, near):
        assert (df["meff"] <= df.index.to_numpy() + 1e-9).all()


def test_the_fit_recovers_an_exponent_it_was_given():
    k = np.array([2, 4, 8, 16, 32, 54], dtype=float)
    red = pd.DataFrame({"meff": 1.3 * k ** 0.7}, index=pd.Index(k, name="k"))
    fit = AC.fit_exponent(red)
    assert fit["free_slope"] == pytest.approx(0.7, abs=1e-6)
    assert fit["free_scale"] == pytest.approx(1.3, abs=1e-6)
    assert fit["free_r2"] > 0.999


def test_effective_trials_stay_between_one_and_n():
    fit = {"exponent": 0.79, "free_slope": 0.714, "free_scale": 1.265}
    for n in (1, 2, 10, 120, 960, 10_000):
        for charitable in (True, False):
            m = AC.effective(n, fit, charitable)
            assert 1.0 <= m <= n, (n, charitable, m)


def test_crediting_the_overlap_lowers_the_bar(built):
    """The whole analysis is charitable only if this holds."""
    for r in built["table"]:
        assert r["independent"] <= r["trials"]
        assert r["noise"] <= r["noise_hi"], r
        assert r["floor"] <= r["floor_hi"], r


def test_the_bar_rises_with_every_agent_added(built):
    curve = built["curve"]
    assert [c["agents"] for c in curve] == list(range(1, 97))
    for key in ("noise", "noise_hi", "floor", "floor_hi"):
        vals = [c[key] for c in curve]
        assert all(b >= a - 1e-9 for a, b in zip(vals, vals[1:])), key
    # and a search is always worse than not searching
    assert curve[0]["floor"] > built["single"]["floor"]
    assert built["single"]["noise"] == pytest.approx(0.0, abs=1e-9)


def test_the_answer_does_not_depend_on_bar_size():
    """Both bars scale with calendar time, not sampling frequency.

    If this failed, a system could lower its own detection floor by quoting
    minute bars, and the chart's headline would be wrong.
    """
    inv = AC.invariance(3.0, 38.6)
    intraday = inv.drop(index="monthly")
    assert intraday["noise"].max() - intraday["noise"].min() < 0.01, inv
    assert intraday["floor"].max() - intraday["floor"].min() < 0.01, inv


def test_breaking_point_inverts_back_to_the_same_trial_count(built):
    fit = built["fit"]
    for b in built["breaking"]:
        if b["agents"] is None:
            # nothing to invert: it already fails at one trial
            assert verify.breaking_trial_count(
                built["years"], b["sharpe"], AC.PPY) is None
            continue
        assert AC.effective(b["trials"], fit) == pytest.approx(
            b["independent"], rel=0.02)
        assert b["agents"] == pytest.approx(b["trials"] / built["ideas"])


def test_the_table_is_recomputed_not_transcribed(built):
    """Rebuild the published table from the published fit and compare."""
    tab = AC.agents_table(built["years"], built["ideas"], built["fit"])
    live = tab.reset_index().to_dict("records")
    assert live == built["table"]


def test_the_page_quotes_both_edges_of_the_extrapolation(built):
    """A page showing only the charitable edge would hide its own uncertainty."""
    if not PAGE.exists():
        pytest.skip("docs/agent-count.html not built")
    html = PAGE.read_text()
    worst = built["table"][-1]
    assert f'{worst["noise"]:.2f} &ndash; {worst["noise_hi"]:.2f}' in html
    assert f'{worst["floor"]:.2f} &ndash; {worst["floor_hi"]:.2f}' in html
    assert f'{built["single"]["floor"]:.2f}' in html
    assert str(built["fit"]["k_max_measured"]) in html
    assert "extrapolation" in html
    # identity never rests on colour alone: both series are named in the plot
    assert html.count("Sharpe needed") >= 2 and html.count("luck supplies") >= 2
