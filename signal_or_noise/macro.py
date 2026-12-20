"""Macro series from FRED/ALFRED, cached, with point-in-time discipline.

Why this module is mostly about dates
-------------------------------------
FRED serves the *latest revised* value for every historical date. Backtesting
on that is lookahead bias of the worst kind: GDP and credit aggregates are
revised for years, so a 1975 "observation" may embody information from 1979.
A macro strategy tested on revised data can look excellent and be unrunnable.

Two defences, both used here.

1. ALFRED vintages. `https://alfred.stlouisfed.org/graph/alfredgraph.csv` takes
   `vintage_date` and needs no API key, giving the series exactly as it stood on
   that day. Where a series has vintages, this is ground truth.

2. A publication lag, where it does not. Each observation is moved to the date
   it plausibly became public. The lags below were measured from real vintages
   rather than assumed -- see `measure_lag()`, and the numbers it produced:

     TOTBKCR     (weekly US bank credit)  ~2 weeks   -> 1 period
     QUSPAM770A  (BIS credit, quarterly)  ~2 quarters

   BIS series were only added to FRED around 2020, so they have no deep vintage
   history and must use the lag. The 2020-06-30 vintage showed Q4-2019 as the
   newest observation, which is where the 2-quarter figure comes from.

The cost of this is real: it throws away genuine information and makes every
result worse. That is the point. A number that survives it is worth something.

Cache: data/macro/{series}.parquet, and data/macro/vintage/{series}@{date}.parquet.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from . import net

FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv"
ALFRED = "https://alfred.stlouisfed.org/graph/alfredgraph.csv"
ROOT = Path(__file__).resolve().parent.parent / "data" / "macro"

# Fallback lag by frequency, in periods of that frequency. Used only when a
# series has no measured entry below.
PUBLICATION_LAG = {"quarterly": 3, "monthly": 2, "weekly": 1, "daily": 0}

# Measured per-series lags, in periods of that series' own frequency. Produced
# by measure_lag() against ALFRED; re-run it to re-check. Prefixes ending in '*'
# match by prefix, for the per-country OECD share-price family.
SERIES_LAG = {
    "QUSPAM770A": ("quarterly", 3),
    "Q*AM770A":   ("quarterly", 3),      # all BIS credit-to-GDP, all countries
    "GDP":        ("quarterly", 2),
    "SPASTT01*":  ("monthly", 2),
    "TOTBKCR":    ("weekly", 1),
    "CPIAUCSL":   ("monthly", 2),
    # WTISPLC is a monthly AVERAGE of a market price, so it is never revised --
    # only completed. ALFRED has it only from recent years; the one vintage that
    # exists (2025-06-30) measures 60 days, the same as CPI. Reasoning from the
    # series' meaning suggests one month would do, but the measurement says two
    # and the measurement wins, as everywhere else in this table.
    "WTISPLC":    ("monthly", 2),
}


def lag_for(series: str, freq: str | None = None) -> tuple[str, int]:
    """The measured (frequency, lag) for a series, else the frequency default."""
    if series in SERIES_LAG:
        return SERIES_LAG[series]
    for pat, val in SERIES_LAG.items():
        if "*" in pat:
            head, _, tail = pat.partition("*")
            if series.startswith(head) and series.endswith(tail):
                return val
    if freq is None:
        raise KeyError(f"no measured lag for {series} and no frequency given")
    return (freq, PUBLICATION_LAG[freq])

# BIS credit to the private non-financial sector, % of GDP, break-adjusted.
# Eight countries with both a long credit series and a long share-price series.
COUNTRIES = ["US", "GB", "JP", "DE", "FR", "CA", "IT", "AU"]


def _cache_path(series: str, vintage: str | None = None) -> Path:
    if vintage:
        return ROOT / "vintage" / f"{series}@{vintage}.parquet"
    return ROOT / f"{series}.parquet"


def _parse(payload: bytes, series: str) -> pd.Series:
    df = pd.read_csv(io.BytesIO(payload))
    if df.empty or df.shape[1] < 2:
        return pd.Series(dtype="float64", name=series)
    date_col, val_col = df.columns[0], df.columns[1]
    out = pd.Series(
        pd.to_numeric(df[val_col], errors="coerce").values,
        index=pd.to_datetime(df[date_col]),
        name=series,
    ).dropna()
    out.index.name = "date"
    return out


def fetch(series: str, vintage: str | None = None, refresh: bool = False) -> pd.Series:
    """One series, cached. `vintage` (YYYY-MM-DD) asks ALFRED for point-in-time."""
    path = _cache_path(series, vintage)
    # A vintage is immutable once it is in the past, so it is cached forever.
    # The latest-revision series is not, so `refresh` re-fetches it.
    if path.exists() and not (refresh and vintage is None):
        s = pd.read_parquet(path)
        return s[s.columns[0]].rename(series)

    if vintage:
        url = f"{ALFRED}?id={series}&vintage_date={vintage}"
    else:
        url = f"{FRED}?id={series}"
    out = _parse(net.get(url, timeout=120), series)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    out.to_frame().to_parquet(tmp)
    tmp.replace(path)
    return out


def measure_lag(series: str, vintages: list[str]) -> pd.DataFrame:
    """How stale was this series on each of these dates?

    Reports, per vintage, the newest observation that existed then and the gap
    to the vintage date. This is how PUBLICATION_LAG was set -- the lags are
    measurements, not guesses, and this function is how you re-check them.
    """
    rows = []
    for v in vintages:
        try:
            s = fetch(series, vintage=v)
        except Exception as e:
            # A 404 means ALFRED holds no vintage for this series. For a market
            # price that is the correct answer, not a failure: prices are not
            # revised, so there is nothing to archive.
            rows.append({"vintage": v, "newest_obs": None, "lag_days": None,
                         "note": f"no vintage ({type(e).__name__})"})
            continue
        if s.empty:
            rows.append({"vintage": v, "newest_obs": None, "lag_days": None,
                         "note": "empty"})
            continue
        newest = s.index.max()
        rows.append({
            "vintage": v,
            "newest_obs": newest.date(),
            "lag_days": (pd.Timestamp(v) - newest).days,
            "note": "",
        })
    return pd.DataFrame(rows)


def as_known(s: pd.Series, freq: str | None = None, *, series: str | None = None) -> pd.Series:
    """Re-index each observation to the date it became public.

    A BIS credit figure stamped 2007-10-01 was not knowable then; with its
    measured three-quarter lag it is treated as arriving 2008-07-01. Every
    signal built from macro data passes through here before it meets a price.

    Pass `series` to use its measured lag; `freq` alone falls back to the
    frequency default.
    """
    name = series or (s.name if isinstance(s.name, str) else None)
    if name:
        freq, lag = lag_for(name, freq)
    else:
        if freq is None:
            raise KeyError("as_known needs a series name or a frequency")
        lag = PUBLICATION_LAG[freq]
    if lag == 0 or s.empty:
        return s
    out = s.copy()
    step = {"quarterly": pd.DateOffset(months=3), "monthly": pd.DateOffset(months=1),
            "weekly": pd.Timedelta(weeks=1), "daily": pd.Timedelta(days=1)}[freq]
    out.index = pd.DatetimeIndex([d + step * lag for d in s.index])
    return out


# --- the signals themselves -------------------------------------------------

def credit_to_gdp(country: str, sector: str = "P") -> pd.Series:
    """BIS credit to the private non-financial sector (P) or households (H),
    as a percent of GDP. Quarterly, break-adjusted."""
    return fetch(f"Q{country}{sector}AM770A")


def credit_growth(credit: pd.Series, quarters: int = 12) -> pd.Series:
    """Baron & Xiong's variable: the change in credit/GDP over `quarters`.

    They use the 3-year change in bank-credit-to-GDP and find it predicts
    *lower* equity returns over the following one to three years, across 20
    countries and 1920-2012. The sign of the hypothesis is therefore negative,
    which matters: it is a pre-registered direction, not something fitted.
    """
    return credit.diff(quarters)


def credit_impulse(credit_stock: pd.Series, quarters: int = 4) -> pd.Series:
    """Biggs-Mayer-Pick / Keen: the change in the *flow* of credit.

    The stock's first difference is the flow of new credit; the impulse is the
    change in that flow. Keen's claim is that the second derivative of debt, not
    its level or growth, is what moves asset prices and employment.
    """
    flow = credit_stock.diff()
    return flow.diff(quarters)


def share_prices(country: str) -> pd.Series:
    """OECD share price index, monthly, ~1957 onwards. Price only -- no
    dividends -- so every return computed from it understates total return.
    Used for *relative* and *predictive* tests, never to claim a total return."""
    return fetch(f"SPASTT01{country}M661N")


def panel(sector: str = "P") -> tuple[pd.DataFrame, pd.DataFrame]:
    """(credit/GDP quarterly, share prices monthly) for all COUNTRIES."""
    credit = pd.DataFrame({c: credit_to_gdp(c, sector) for c in COUNTRIES}).sort_index()
    prices = pd.DataFrame({c: share_prices(c) for c in COUNTRIES}).sort_index()
    return credit, prices
