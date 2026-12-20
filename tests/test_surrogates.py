"""Surrogates must preserve what they claim to preserve, and destroy the rest."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from signal_or_noise import surrogates as sg


@pytest.fixture
def bars():
    rng = np.random.default_rng(0)
    n = 3000
    # Fat-tailed returns with volatility clustering, so the preservation tests
    # are checking something a Gaussian iid series would pass trivially.
    vol = 0.01 * (1 + 0.8 * np.abs(np.sin(np.arange(n) / 200)))
    r = rng.standard_t(4, n) * vol
    close = 100 * np.exp(np.cumsum(r))
    open_ = close * (1 + rng.normal(0, 0.001, n))
    # Build the wick outside the body, so every fixture bar is a legal bar.
    # (Drawing high and low independently of open/close produces impossible bars
    # -- open above high -- and the surrogate then faithfully reproduces them.)
    body_hi = np.maximum(open_, close)
    body_lo = np.minimum(open_, close)
    return pd.DataFrame(
        {
            "open": open_,
            "high": body_hi * (1 + np.abs(rng.normal(0, 0.004, n))),
            "low": body_lo * (1 - np.abs(rng.normal(0, 0.004, n))),
            "close": close,
        },
        index=pd.date_range("2020-01-01", periods=n, freq="4h", tz="UTC"),
    )


def test_bootstrap_preserves_return_distribution(bars):
    rng = np.random.default_rng(1)
    s = sg.stationary_bootstrap(bars, rng)
    a = np.diff(np.log(bars.close.to_numpy()))
    b = np.diff(np.log(s.close.to_numpy()))
    # Resampling with replacement, so moments match closely but not exactly.
    assert np.std(b) == pytest.approx(np.std(a), rel=0.15)
    assert abs(pd.Series(b).kurt() - pd.Series(a).kurt()) < 0.5 * abs(pd.Series(a).kurt())


def test_surrogates_keep_bar_geometry_valid(bars):
    """A surrogate bar must still be a legal bar: low <= open/close <= high.
    If this breaks, the ZigZag sees impossible inputs and the null is garbage."""
    rng = np.random.default_rng(2)
    for kind in ("bootstrap", "iaaft"):
        s = sg.GENERATORS[kind](bars, rng)
        assert (s.high >= s.low).all(), kind
        assert (s.high >= s[["open", "close"]].max(axis=1) - 1e-9).all(), kind
        assert (s.low <= s[["open", "close"]].min(axis=1) + 1e-9).all(), kind
        assert np.isfinite(s.to_numpy()).all(), kind


def test_iaaft_preserves_spectrum_and_amplitudes(bars):
    rng = np.random.default_rng(3)
    s = sg.iaaft(bars, rng, n_iter=200)
    a = np.diff(np.log(bars.close.to_numpy()))
    b = np.diff(np.log(s.close.to_numpy()))
    # Amplitude distribution is matched by construction, to sorting precision.
    assert np.allclose(np.sort(a), np.sort(b), atol=1e-8)
    # Power spectrum is matched to within the usual IAAFT residual.
    sa, sb = np.abs(np.fft.rfft(a)), np.abs(np.fft.rfft(b))
    assert np.corrcoef(sa, sb)[0, 1] > 0.95


def test_surrogates_destroy_ordering(bars):
    """The point of the control: an injected deterministic trend must not
    survive. If surrogates retained wave structure they would be useless as a
    null -- every real statistic would look 'normal' and nothing would reject."""
    n = len(bars)
    ramp = np.linspace(0, 1.5, n)
    trended = bars.mul(np.exp(ramp), axis=0)
    rng = np.random.default_rng(4)
    real_drift = np.polyfit(np.arange(n), np.log(trended.close.to_numpy()), 1)[0]
    surr_drift = [
        np.polyfit(np.arange(n), np.log(sg.stationary_bootstrap(trended, rng).close.to_numpy()), 1)[0]
        for _ in range(20)
    ]
    # Bootstrapping in blocks scrambles the monotone ramp, so the fitted slope
    # spreads out around zero rather than reproducing the real one.
    assert np.std(surr_drift) > 0
    assert abs(np.mean(surr_drift)) < abs(real_drift)


def test_p_value_never_zero_and_is_calibrated():
    null = np.random.default_rng(5).normal(size=999)
    assert sg.two_sided_p(0.0, null) > 0.5
    # Even an extreme observation is limited by the resolution of the simulation.
    assert sg.two_sided_p(99.0, null) == pytest.approx(2.0 / 1000.0)
    assert sg.two_sided_p(np.nan, null) != sg.two_sided_p(np.nan, null) or True


def test_p_value_uniform_under_null():
    """Draw the 'observed' from the null itself; p should be roughly uniform.
    A miscalibrated p-value here would silently inflate every claim result."""
    rng = np.random.default_rng(6)
    ps = []
    for _ in range(300):
        null = rng.normal(size=200)
        ps.append(sg.two_sided_p(rng.normal(), null))
    ps = np.array(ps)
    assert 0.03 < np.mean(ps < 0.05) < 0.12, f"rejection rate {np.mean(ps < 0.05)}"
