"""The parts of the claim harness that fail silently when wrong.

Each test here corresponds to a way a result can look completely reasonable
while being worthless: a sentinel value read as a return, a cohort forecast
that quietly invents unborn people, a z-score computed over the whole sample,
or a standard error that ignores the overlap it was built from.
"""

import numpy as np
import pandas as pd
import pytest

from signal_or_noise import audit, demog, french


# --- Ken French parsing ------------------------------------------------------

SAMPLE = """This file was created using the 202610 CRSP database.

  Average Value Weighted Returns -- Monthly
,Agric,Soda
192607,   2.36, -99.99
192608,   2.23, -99.99
202601,   1.00,   2.00

  Average Equal Weighted Returns -- Monthly
,Agric,Soda
192607, 999.00, 999.00
"""


def test_section_picks_the_requested_table_only():
    """The file stacks several tables. Grabbing the wrong one, or running past
    the end into the next, silently mixes value- and equal-weighted returns."""
    df = french._section(SAMPLE, "Average Value Weighted Returns -- Monthly")
    assert len(df) == 3, f"should stop at the equal-weighted header, got {len(df)}"
    assert 999.0 not in df.values, "ran past the end into the next table"


def test_missing_sentinels_do_not_become_returns():
    """-99.99 left alone reads as a -99.99% monthly return, which would wreck
    any portfolio containing a young industry."""
    df = french._section(SAMPLE, "Average Value Weighted Returns -- Monthly")
    assert df["Soda"].iloc[:2].isna().all(), "-99.99 must become NaN, not a return"
    assert df["Soda"].iloc[2] == pytest.approx(0.02), "percent must convert to decimal"
    assert df.min().min() > -1.0, "no return below -100%"


# --- demographic cohort forecasts --------------------------------------------

def _pop():
    years = range(2000, 2011)
    return pd.DataFrame({a: [1000.0 + a + y for y in years] for a in range(0, 101)},
                        index=list(years))


def test_cohort_forecast_refuses_the_unborn():
    """A band that is not yet born cannot be forecast from living people.
    Returning a number here would be a fertility assumption in disguise."""
    pop = _pop()
    assert demog.cohort_forecast(pop, 0, 14, 10).isna().all()
    assert demog.cohort_forecast(pop, 10, 19, 10).notna().all()


def test_cohort_forecast_is_just_aging_todays_people():
    """The forecast must equal a count taken today, never anything later."""
    pop = _pop()
    fc = demog.cohort_forecast(pop, 30, 39, 10)
    today = demog.cohort_size(pop, 20, 29)
    pd.testing.assert_series_equal(fc, today, check_names=False)


def test_forecast_growth_uses_no_future_rows():
    """Truncating the population table must not change earlier forecasts."""
    pop = _pop()
    full = demog.forecast_growth(pop, 40, 49, 5, 10)
    short = demog.forecast_growth(pop.loc[:2005], 40, 49, 5, 10)
    pd.testing.assert_series_equal(full.loc[:2005], short, check_names=False)


# --- inference ---------------------------------------------------------------

def test_lags_scale_with_horizon():
    """Fixed lags of 4 on a 12-period overlapping return inflate t. On the
    energy claim that was PASS vs FAIL."""
    assert audit.lags_for(1) == 4
    assert audit.lags_for(12) >= 12
    assert audit.lags_for(24) > audit.lags_for(12)


def test_newey_west_is_more_conservative_than_naive_on_overlapping_data():
    rng = np.random.default_rng(0)
    base = pd.Series(rng.normal(0.01, 0.05, 600),
                     index=pd.date_range("1970-01-31", periods=600, freq="ME"))
    overlapping = audit.forward_return(base, 12).dropna()
    _, t_nw, n = audit.newey_west_t(overlapping, lags=audit.lags_for(12))
    t_naive = overlapping.mean() / (overlapping.std() / np.sqrt(n))
    assert abs(t_nw) < abs(t_naive), "overlap must widen the standard error"


def test_timing_zscore_is_expanding_not_full_sample():
    """A full-sample mean and sd are not knowable at the time and would leak
    the future into every position. Truncating the input must leave earlier
    positions untouched."""
    rng = np.random.default_rng(1)
    idx = pd.date_range("1970-01-31", periods=400, freq="ME")
    sig = pd.Series(rng.normal(size=400), index=idx)
    fwd = pd.Series(rng.normal(size=400), index=idx)
    full = audit.timing(sig, fwd, +1)
    short = audit.timing(sig.loc[:"1990-12-31"], fwd.loc[:"1990-12-31"], +1)
    pd.testing.assert_series_equal(full.loc[:"1990-12-31"].dropna(),
                                   short.dropna(), check_names=False)


def test_forward_return_never_reaches_backwards():
    """fwd at t must describe t+1 onwards only."""
    r = pd.Series([0.1, 0.2, 0.3, 0.4],
                  index=pd.date_range("2000-01-31", periods=4, freq="ME"))
    fwd = audit.forward_return(r, 2)
    assert fwd.iloc[0] == pytest.approx(1.2 * 1.3 - 1), "should be periods 2 and 3"
    assert pd.isna(fwd.iloc[-1]), "no forward return exists at the end"


def test_claim_requires_a_predeclared_primary_horizon():
    with pytest.raises(AssertionError):
        audit.Claim(key="x", source="s", statement="t", direction=1,
                     horizons=(4, 8), primary=12, split="2000-01-01")
    with pytest.raises(AssertionError):
        audit.Claim(key="x", source="s", statement="t", direction=0,
                     horizons=(4,), primary=4, split="2000-01-01")
