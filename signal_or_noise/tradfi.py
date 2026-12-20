"""Daily cross-asset bars from Tiingo, cached to parquet like the crypto loader.

Exists because the crypto universe has an effective breadth of 1.77. The 25
perps the agent holds correlate at 0.55 on average, so a 25-name book is placing
under two independent bets and the square-root-of-breadth term that makes a thin
edge into a tradeable one never materialises. No amount of tuning inside crypto
fixes that; it needs return streams that are not all the same bet.

Uses **adjusted** prices throughout. For bond and credit ETFs most of the total
return is the distribution, so momentum computed on unadjusted closes would be
measuring the wrong series -- a fund that yields 4% and holds its price flat
looks like a downtrend every ex-date.

The token is read from ~/.config/signal-or-noise/tiingo_token (0600, outside the repo)
or the TIINGO_TOKEN environment variable. It is never logged and never
committed. Tiingo's free tier allows personal research use only: a commercial
deployment needs their Commercial plan, which is a licence question, not a
technical one.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import requests

from . import net

ROOT = Path(__file__).resolve().parent.parent / "data" / "tradfi"
BASE = "https://api.tiingo.com/tiingo/daily"
TOKEN_FILE = Path.home() / ".config" / "signal-or-noise" / "tiingo_token"

# Columns are named to match data.load_klines so the rest of the stack does not
# have to care which market a frame came from.
KEEP = ["open", "high", "low", "close", "volume"]

# A cross-asset trend universe: the asset classes Moskowitz, Ooi & Pedersen
# (already in this project's references) ran time-series momentum across, in the
# liquid ETF form a retail account can actually hold. Chosen for history length
# and liquidity, not for past performance -- these were fixed before any return
# was computed.
UNIVERSE = {
    "equity_us": ["SPY", "QQQ", "IWM"],
    "equity_intl": ["EFA", "EEM"],
    "rates": ["TLT", "IEF", "SHY"],
    "credit": ["LQD", "HYG", "EMB"],
    "inflation": ["TIP"],
    "commodity": ["GLD", "SLV", "DBC", "USO", "DBA"],
    "fx": ["UUP", "FXE", "FXY", "FXB"],
    "property": ["VNQ", "IYR"],
}
ALL = [s for v in UNIVERSE.values() for s in v]
SECTOR_OF = {s: k for k, v in UNIVERSE.items() for s in v}


def token() -> str:
    tok = os.environ.get("TIINGO_TOKEN")
    if tok:
        return tok.strip()
    if TOKEN_FILE.exists():
        return TOKEN_FILE.read_text(encoding="utf-8").strip()
    raise RuntimeError(
        f"no Tiingo token: set TIINGO_TOKEN or write it to {TOKEN_FILE} (chmod 600)")


def _session() -> requests.Session:
    s = net.session()
    s.headers.update({"Content-Type": "application/json",
                      "Authorization": f"Token {token()}"})
    return s


def load_daily(symbol: str, start: str = "2005-01-01", end: str = "2030-01-01",
               refresh: bool = False) -> pd.DataFrame:
    """Adjusted daily OHLCV for one symbol, UTC-indexed, cached to parquet.

    One file per symbol rather than per month: these are a few thousand rows for
    a whole history, so the crypto loader's month sharding would be all overhead.
    A refresh refetches the whole series, which is cheap and avoids the
    partial-month trap the crypto cache had.
    """
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / f"{symbol}.parquet"
    if path.exists() and not refresh:
        df = pd.read_parquet(path)
    else:
        r = _session().get(f"{BASE}/{symbol}/prices",
                           params={"startDate": start, "endDate": end,
                                   "resampleFreq": "daily"}, timeout=90)
        r.raise_for_status()
        rows = r.json()
        if not rows:
            return pd.DataFrame(columns=KEEP)
        df = pd.DataFrame(rows)
        df.index = pd.to_datetime(df["date"], utc=True).dt.normalize()
        df.index.name = "ts"
        # Adjusted series only. See the module docstring: on a bond ETF the
        # unadjusted close is not the thing momentum is supposed to see.
        df = df[["adjOpen", "adjHigh", "adjLow", "adjClose", "adjVolume"]]
        df.columns = KEEP
        df = df.astype("float64").sort_index()
        tmp = path.with_suffix(".parquet.tmp")
        df.to_parquet(tmp)
        tmp.replace(path)
    return df.loc[(df.index >= pd.Timestamp(start, tz="UTC"))
                  & (df.index < pd.Timestamp(end, tz="UTC"))]


def load_panel(symbols: list[str] | None = None, start: str = "2005-01-01",
               end: str = "2030-01-01", refresh: bool = False) -> dict[str, pd.DataFrame]:
    out = {}
    for s in symbols or ALL:
        try:
            df = load_daily(s, start, end, refresh=refresh)
        except Exception as e:
            print(f"  {s}: {type(e).__name__}: {str(e)[:60]}")
            continue
        if not df.empty:
            out[s] = df
    return out


def closes(bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Aligned adjusted closes. Calendar-aware: these markets are closed at
    weekends and on holidays, unlike the perps, so the union index carries NaNs
    that must not be forward-filled into fake trading days."""
    return pd.DataFrame({s: d["close"] for s, d in bars.items()}).sort_index()


TICKERS_URL = ("https://apimedia.tiingo.com/docs/tiingo/daily/"
               "supported_tickers.zip")


def supported_tickers(refresh: bool = False) -> pd.DataFrame:
    """Every instrument Tiingo covers, with its first and last trading day.

    Published openly by Tiingo -- no token, unlike `load_daily`. The same
    personal-use terms apply to this project's use of it.

    It is here for one reason: the `endDate` column records *delisted*
    instruments, so the file is a survivorship record. A fund you are shown has
    already passed through a filter, and this is the only free source in the
    project that measures the filter rather than assuming it away.

    One limitation, and it is load-bearing: the earliest delisting in the file
    is 2010-01-08, which is where Tiingo's coverage begins. Anything that died
    before then is simply absent, so survival rates for pre-2010 launch cohorts
    are overstated and must not be quoted. Cohorts from 2010 on are sound.
    """
    cache = ROOT / "supported_tickers.parquet"
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)
    import io
    import zipfile
    from . import net
    payload = net.get(TICKERS_URL, timeout=180)
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        df = pd.read_csv(io.BytesIO(z.read(name)),
                         parse_dates=["startDate", "endDate"])
    ROOT.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".parquet.tmp")
    df.to_parquet(tmp)
    tmp.replace(cache)
    return df


US_EXCHANGES = ("NYSE ARCA", "NASDAQ", "BATS", "NYSE", "AMEX", "NYSE MKT")
COVERAGE_BEGINS = "2010-01-01"


def etf_survival(refresh: bool = False) -> pd.DataFrame:
    """US-listed ETFs by launch year: how many launched, how many still trade.

    Cohorts before `COVERAGE_BEGINS` are returned but flagged `truncated`,
    because funds that died before Tiingo's coverage started are missing from
    the file entirely and their cohorts therefore look healthier than they were.
    """
    df = supported_tickers(refresh=refresh)
    us = df[(df.priceCurrency == "USD") & (df.assetType == "ETF")
            & df.exchange.isin(US_EXCHANGES)].dropna(
        subset=["startDate", "endDate"])
    last = us.endDate.max()
    alive = us.endDate >= last - pd.Timedelta(days=10)
    us = us.assign(alive=alive, cohort=us.startDate.dt.year)
    g = us.groupby("cohort").agg(launched=("ticker", "size"),
                                 alive=("alive", "sum"))
    g["dead"] = g.launched - g.alive
    g["survival"] = g.alive / g.launched
    g["truncated"] = g.index < pd.Timestamp(COVERAGE_BEGINS).year
    g.attrs["as_of"] = last
    return g
