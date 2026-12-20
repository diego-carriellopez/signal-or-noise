"""Ken French's industry portfolios, cached.

Monthly value-weighted returns for 48 industry portfolios back to July 1926 --
the standard academic source for industry returns, and the one DellaVigna &
Pollet (2007) used. Free, no key, no registration.

Two format details that will silently corrupt a result if ignored:

1. The CSV is several stacked tables in one file, separated by blank lines and
   prose headers ("Average Value Weighted Returns -- Monthly", then equal
   weighted, then annual, then firm counts, then average size, then BE/ME).
   Reading it with a plain read_csv concatenates incompatible tables.
2. Missing data is -99.99 or -999, not blank. Left alone, a missing month
   reads as a -99.99% return. An industry with no firms yet (Soda and Hlth in
   1926, for instance) is all -99.99 for decades.

Returns are in percent in the file and are converted to decimals here.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd

from . import net

URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
       "48_Industry_Portfolios_CSV.zip")
FACTORS_URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
               "F-F_Research_Data_Factors_CSV.zip")
MOMENTUM_URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
                "F-F_Momentum_Factor_CSV.zip")
SIZE_MOM_URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
                "6_Portfolios_ME_Prior_12_2_CSV.zip")
ROOT = Path(__file__).resolve().parent.parent / "data" / "french"

MISSING = (-99.99, -999.0, -99.99)

# Gave's split: who sells energy versus who buys it. Assigned from the industry
# definitions, before any return was looked at.
PRODUCERS = ["Oil", "Coal", "Mines", "Gold"]
CONSUMERS = ["Autos", "Trans", "Rtail", "Txtls", "Chems", "Steel", "BldMt",
             "Whlsl", "Meals", "Hshld", "Clths"]


def _section(text: str, header: str) -> pd.DataFrame:
    """Pull one stacked table out of the file by its prose header."""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if header in l)
    rows = []
    cols = None
    for l in lines[start + 1:]:
        s = l.strip()
        if not s:
            if rows:          # blank line after data ends this table
                break
            continue
        if s.startswith(","):
            cols = [c.strip() for c in s.split(",")[1:]]
            continue
        head = s.split(",")[0].strip()
        if not head.isdigit():
            break             # next prose header
        rows.append([c.strip() for c in s.split(",")])
    df = pd.DataFrame(rows).set_index(0)
    df.columns = cols[:df.shape[1]]
    df = df.apply(pd.to_numeric, errors="coerce")
    df.index = pd.to_datetime(df.index, format="%Y%m") + pd.offsets.MonthEnd(0)
    df.index.name = "date"
    for m in MISSING:
        df = df.mask(df <= m + 1e-9)
    return df / 100.0


def industries(refresh: bool = False) -> pd.DataFrame:
    """Monthly value-weighted industry returns, as decimals. NaN where absent."""
    cache = ROOT / "industries_vw_monthly.parquet"
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)
    payload = net.get(URL, timeout=180)
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        text = z.read(name).decode("latin-1")
    df = _section(text, "Average Value Weighted Returns -- Monthly")
    ROOT.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".parquet.tmp")
    df.to_parquet(tmp)
    tmp.replace(cache)
    return df


def factors(refresh: bool = False) -> pd.DataFrame:
    """Fama-French 3 factors + RF, monthly, as decimals.

    Needed so an industry result can be reported net of market beta: 'energy
    producers beat consumers' is not interesting if it is just a beta tilt.
    """
    cache = ROOT / "ff3_monthly.parquet"
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)
    payload = net.get(FACTORS_URL, timeout=180)
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        text = z.read(name).decode("latin-1")
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().startswith(",Mkt-RF"))
    rows = []
    for l in lines[start + 1:]:
        s = l.strip()
        if not s or not s.split(",")[0].strip().isdigit():
            break
        p = [c.strip() for c in s.split(",")]
        if len(p[0]) != 6:      # annual block that follows uses 4-digit years
            break
        rows.append(p)
    df = pd.DataFrame(rows).set_index(0)
    df.columns = ["Mkt-RF", "SMB", "HML", "RF"][:df.shape[1]]
    df = df.apply(pd.to_numeric, errors="coerce")
    df.index = pd.to_datetime(df.index, format="%Y%m") + pd.offsets.MonthEnd(0)
    df.index.name = "date"
    ROOT.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".parquet.tmp")
    (df / 100.0).to_parquet(tmp)
    tmp.replace(cache)
    return df / 100.0


def risk_free(index, annual: bool = False):
    """Realized risk-free rate aligned to `index`, from the Fama-French RF series.

    Exists because a CONSTANT rate is wrong for any retrospective test. The
    project used 4.3% -- the 3-month T-bill in December 2026 -- as a flat
    subtraction across 2006-2026, a window whose realized mean was 1.675%/yr
    and which held nine years near zero (2009-2015 averaged 0.043%/yr). That
    2.6pp error made every excess-return Sharpe look roughly half its true
    size, and the years-to-confirm figures derived from them roughly four
    times too long.

    A constant forward hurdle is still legitimate for asking "would I rather
    hold cash at today's rate?". It is not legitimate for asking "was this
    significant historically?". The two questions need different rates and
    the code should not quietly use one for both.

    Returns a daily-rate series when `annual` is False.
    """
    import pandas as pd

    rf = factors()["RF"].dropna()          # monthly, decimal
    idx = pd.DatetimeIndex(index)
    key = idx.tz_localize(None) if idx.tz is not None else idx
    monthly = rf.reindex(key.to_period("M").to_timestamp("M").unique())
    out = monthly.reindex(key.to_period("M").to_timestamp("M")).to_numpy()
    out = pd.Series(out, index=idx).ffill()
    return out * 12.0 if annual else out / 21.0   # ~21 trading days per month


def _monthly_block(text: str, first_col: str, names: list[str]) -> pd.DataFrame:
    """Read the leading monthly table of a Fama-French factor file.

    These files put a monthly table first and an annual one after it, both with
    an integer first column. The monthly keys are YYYYMM (six digits) and the
    annual ones YYYY (four), which is the only thing separating the two -- so
    the length check below is load-bearing, not defensive. Without it the
    annual rows are appended as if they were months and every statistic that
    annualises by sqrt(12) is quietly wrong.
    """
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines)
                 if l.strip().startswith(f",{first_col}"))
    rows = []
    for l in lines[start + 1:]:
        s = l.strip()
        if not s or not s.split(",")[0].strip().isdigit():
            break
        p = [c.strip() for c in s.split(",")]
        if len(p[0]) != 6:
            break
        rows.append(p)
    df = pd.DataFrame(rows).set_index(0)
    df.columns = names[:df.shape[1]]
    df = df.apply(pd.to_numeric, errors="coerce")
    df.index = pd.to_datetime(df.index, format="%Y%m") + pd.offsets.MonthEnd(0)
    df.index.name = "date"
    for m in MISSING:
        df = df.mask(df <= m + 1e-9)
    return df / 100.0


def momentum(refresh: bool = False) -> pd.Series:
    """Fama-French UMD: cross-sectional momentum, monthly from July 1926.

    The long/short winners-minus-losers portfolio of Jegadeesh & Titman (1993),
    as maintained by Ken French. It is the cross-sectional counterpart to the
    AQR time-series factor in `signal_or_noise.aqr`, and between them they cover both
    momentum families this project's agents belong to -- `xsmom` here, `tsmom`
    there -- over a century rather than six years.

    A paper portfolio with no transaction costs and no capacity limit, so it is
    an upper bound on what the effect was worth, not an estimate of what anyone
    earned from it.
    """
    cache = ROOT / "umd_monthly.parquet"
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)["Mom"]
    payload = net.get(MOMENTUM_URL, timeout=180)
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        text = z.read(name).decode("latin-1")
    df = _monthly_block(text, "Mom", ["Mom"])
    ROOT.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".parquet.tmp")
    df.to_parquet(tmp)
    tmp.replace(cache)
    return df["Mom"]


SIZE_MOM_COLS = ["SMALL LoPRIOR", "ME1 PRIOR2", "SMALL HiPRIOR",
                 "BIG LoPRIOR", "ME2 PRIOR2", "BIG HiPRIOR"]


def size_momentum(refresh: bool = False) -> pd.DataFrame:
    """Six portfolios on size and prior 12-2 return, monthly from July 1926.

    This exists to test ONE question that UMD alone cannot answer: is
    momentum's post-publication decay caused by people trading it away, or by
    the regime?

    The capacity argument gives a prediction sharp enough to be wrong. Big-cap
    momentum is what an institution can actually run at size -- deep books,
    cheap borrow, an ETF wrapper. Small-cap momentum is capacity-constrained
    and expensive to short, so it is the harder one to arbitrage away. If
    adoption drives the decay, the BIG leg must decay more than the SMALL leg.
    If a common regime drives it, both decay together.

    Returns the six value-weighted portfolios; `size_momentum_legs` builds the
    two long/short spreads from them.
    """
    cache = ROOT / "size_momentum_monthly.parquet"
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)
    payload = net.get(SIZE_MOM_URL, timeout=180)
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        text = z.read(name).decode("latin-1")
    df = _monthly_block(text, "SMALL LoPRIOR", SIZE_MOM_COLS)
    ROOT.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".parquet.tmp")
    df.to_parquet(tmp)
    tmp.replace(cache)
    return df


def size_momentum_legs(refresh: bool = False) -> pd.DataFrame:
    """Winners-minus-losers within small caps and within big caps.

    Each leg is self-financing inside its own size bucket, so the pair differs
    in capacity and arbitrage cost and not in what it is measuring. UMD itself
    is roughly the average of the two.
    """
    df = size_momentum(refresh=refresh)
    return pd.DataFrame({
        "small": df["SMALL HiPRIOR"] - df["SMALL LoPRIOR"],
        "big": df["BIG HiPRIOR"] - df["BIG LoPRIOR"],
    }).dropna()
