"""AQR's published time-series momentum factors, cached.

The project's own strategies are measured on 2,178 days of one market. The
obvious objection to every negative result in FINDINGS 15-20 is that the window
is short, the market is strange, and the implementation might be wrong. This
module removes that objection by testing the *phenomenon* rather than this
project's version of it, on the data the people who discovered it publish.

`Time-Series-Momentum-Factors-Monthly.xlsx` is the updated and extended version
of the portfolios in Moskowitz, Ooi & Pedersen (2012), "Time Series Momentum",
Journal of Financial Economics 104(2), 228-250 -- a 12-month lookback with a
one-month holding period, long/short, across global equity index, currency,
fixed income and commodity futures. Monthly excess returns from January 1985.

Terms, which matter
-------------------
The series are copyright Moskowitz, Ooi & Pedersen and maintained by AQR, who
publish them for research use. The spreadsheet is therefore cached under
`data/aqr/` -- which is gitignored -- and never committed, the same rule this
project applies to the course PDFs and the Tiingo cache. The loader downloads
it; the repository redistributes nothing.

AQR reconstructs the full history each time the file is updated, so a number
quoted from it is a number from a particular download. `tsmom()` records the
download date in the cache so a result can be traced to one.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from . import net

URL = ("https://www.aqr.com/-/media/AQR/Documents/Insights/Data-Sets/"
       "Time-Series-Momentum-Factors-Monthly.xlsx")
ROOT = Path(__file__).resolve().parent.parent / "data" / "aqr"
SHEET = "TSMOM Factors"

# The sheet opens with twelve rows of prose and a citation, then a header row,
# then the table. Found by reading the file, not assumed: `_find_header` checks.
CLASSES = {
    "TSMOM": "all assets",
    "TSMOM^CM": "commodities",
    "TSMOM^EQ": "global equity indices",
    "TSMOM^FI": "fixed income",
    "TSMOM^FX": "currencies",
}

# Moskowitz, Ooi & Pedersen was published in 2012. Splitting there is the one
# break this project treats as pre-registered: it is the paper's own date, not
# a date chosen by looking at the series. Everything else is reported as a
# decade-by-decade table so no single break carries an argument.
PUBLISHED = "2012-01-01"


def _find_header(raw: pd.DataFrame) -> int:
    """Row index of the header, located by its contents.

    Hard-coding `header=17` would break silently the next time AQR adds a line
    of prose -- and breaking silently here means reading the first data row as
    column names and losing a month without an error.
    """
    for i in range(min(40, len(raw))):
        vals = [str(v).strip() for v in raw.iloc[i].tolist()]
        if "TSMOM" in vals:
            return i
    raise ValueError(f"no header row containing 'TSMOM' in the first 40 rows "
                     f"of {SHEET!r}; the file layout changed")


def tsmom(refresh: bool = False) -> pd.DataFrame:
    """Monthly excess returns of the TSMOM factors, as decimals.

    Columns are `CLASSES`; the index is month-end timestamps.
    """
    cache = ROOT / "tsmom_monthly.parquet"
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)

    ROOT.mkdir(parents=True, exist_ok=True)
    payload = net.get(URL, timeout=300)
    xlsx = ROOT / "tsmom.xlsx"
    xlsx.write_bytes(payload)

    raw = pd.read_excel(xlsx, sheet_name=SHEET, header=None)
    hdr = _find_header(raw)
    df = pd.read_excel(xlsx, sheet_name=SHEET, header=hdr)
    df = df.rename(columns={df.columns[0]: "date"}).dropna(subset=["date"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").astype(float)
    df.index.name = "date"
    df = df[[c for c in CLASSES if c in df.columns]]
    if df.empty or "TSMOM" not in df.columns:
        raise ValueError("TSMOM column missing after parsing; layout changed")
    df.attrs["downloaded"] = str(date.today())

    tmp = cache.with_suffix(".parquet.tmp")
    df.to_parquet(tmp)
    tmp.replace(cache)
    return df
