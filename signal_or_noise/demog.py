"""US population by single year of age, and cohort forecasts from it.

Source: UN World Population Prospects 2024, single-age estimates 1950-2023.
Cached as data/demog/us_population_by_age.parquet (116 KB) by
scripts/fetch_demog.py; the 62 MB source archive is not kept.

Why cohort forecasts need no projection model
---------------------------------------------
DellaVigna & Pollet's (2007) insight is that near-future cohort sizes are
already known, because people age deterministically. Everyone who will be 30 in
ten years is 20 today, and you can count them.

`cohort_forecast` uses only that. The forecast size of age band [x, y] at t+k
is the count of people aged [x-k, y-k] TODAY. No fertility assumption, no
mortality model, nothing from after t. When x-k < 0 the band is not yet born at
t and the forecast is refused rather than guessed -- which is why an industry
keyed to small children cannot be forecast ten years out from this data alone.

Mortality and net migration are ignored, as they largely are in the original
for this purpose: over five to ten years and away from the oldest ages they
move cohort sizes by a few percent, far less than the cohort-size swings the
effect is about.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "data" / "demog"
CACHE = ROOT / "us_population_by_age.parquet"


def population() -> pd.DataFrame:
    """Rows = year, columns = single year of age (0..100), values = thousands."""
    if not CACHE.exists():
        raise FileNotFoundError(
            f"{CACHE} missing -- run scripts/fetch_demog.py to build it")
    df = pd.read_parquet(CACHE)
    df.columns = [int(c) for c in df.columns]
    return df.sort_index()


def cohort_size(pop: pd.DataFrame, lo: int, hi: int) -> pd.Series:
    """Headcount aged [lo, hi] inclusive, per year."""
    ages = [a for a in pop.columns if lo <= a <= hi]
    return pop[ages].sum(axis=1)


def cohort_forecast(pop: pd.DataFrame, lo: int, hi: int, k: int) -> pd.Series:
    """Forecast size of age band [lo, hi] k years ahead, using only today.

    Returns NaN where the band is not yet born (lo - k < 0), rather than
    substituting a fertility assumption.
    """
    if lo - k < 0:
        return pd.Series(float("nan"), index=pop.index)
    return cohort_size(pop, lo - k, hi - k)


def forecast_growth(pop: pd.DataFrame, lo: int, hi: int,
                    k_from: int, k_to: int) -> pd.Series:
    """Annualised growth of a band between t+k_from and t+k_to, known at t.

    This is DellaVigna & Pollet's predictor: demand growth over a window that
    begins several years out. Their finding is that the FAR window (5-10 years)
    predicts industry returns while the NEAR one does not, which they read as
    investors pricing the near term and under-reacting to the far term.
    """
    a = cohort_forecast(pop, lo, hi, k_from)
    b = cohort_forecast(pop, lo, hi, k_to)
    years = k_to - k_from
    return ((b / a) ** (1.0 / years) - 1.0).replace([float("inf"), -float("inf")], float("nan"))
