"""Bulk OHLCV + funding loader for data.binance.vision, cached to parquet.

The public archive is preferable to the REST API here: we need millions of 1m bars
for fill-resolution, and paginating /klines at 1000 rows a call would take hours.

Three format inconsistencies in the archive that this module normalises, all of
them verified against real files rather than assumed:

1. Timestamp units changed. `spot/.../BTCUSDT-1m-2020-03.csv` uses milliseconds
   (13 digits); `...-2025-01.csv` uses microseconds (16 digits). Detected per file
   from the magnitude of the first value, never hardcoded by date.
2. Header rows are inconsistent. `futures/um` files and all `fundingRate` files
   carry one; spot kline files do not, in any year sampled.
3. Column count varies (11 vs 12) as the trailing `ignore` column comes and goes.

Cache layout: data/{market}/{symbol}/{interval}/{YYYY-MM}.parquet, one file per
month. Months are fetched at most once; a missing month is recorded so we do not
re-probe a listing that will never exist (pre-listing history, delisted symbols).
"""

from __future__ import annotations

import io
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from . import net

BASE = "https://data.binance.vision/data"
ROOT = Path(__file__).resolve().parent.parent / "data"

KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
]
KEEP = ["open", "high", "low", "close", "volume", "quote_volume", "count"]


@dataclass(frozen=True)
class Market:
    """`spot` or `um` (USD-M perpetual futures)."""

    kind: str

    @property
    def prefix(self) -> str:
        return "spot" if self.kind == "spot" else "futures/um"


SPOT = Market("spot")
UM = Market("um")


def _months(start: str, end: str) -> list[str]:
    return [d.strftime("%Y-%m") for d in pd.date_range(start, end, freq="MS")]


def _to_utc(series: pd.Series) -> pd.DatetimeIndex:
    """Convert an integer epoch column to UTC, detecting ms vs us per file.

    A millisecond epoch for any date this decade is 13 digits (~1.7e12); a
    microsecond epoch is 16 (~1.7e15). The gap is three orders of magnitude, so
    a threshold of 1e14 separates them with no realistic ambiguity.
    """
    v = pd.to_numeric(series)
    unit = "us" if v.iloc[0] > 1e14 else "ms"
    return pd.to_datetime(v, unit=unit, utc=True)


def _read_zip_csv(payload: bytes) -> pd.DataFrame:
    """Parse one archive zip, tolerating the header/column-count variations."""
    zf = zipfile.ZipFile(io.BytesIO(payload))
    name = zf.namelist()[0]
    raw = zf.read(name)
    first = raw.split(b"\n", 1)[0].decode("utf-8", "replace")
    # A header row starts with a letter; a data row starts with a digit.
    has_header = first.lstrip()[:1].isalpha()
    return pd.read_csv(
        io.BytesIO(raw),
        header=0 if has_header else None,
        names=None if has_header else KLINE_COLS[: first.count(",") + 1],
    )


class TransientFetchError(Exception):
    """A fetch failed for a reason that may not persist (timeout, 5xx, DNS).

    Distinct from a 404, which means the archive genuinely has no such file.
    The difference decides whether an absence may be cached: see _cache_month.
    """


# The archive publishes a month's file some days after the month ends. Until
# then its absence is expected and temporary, not a fact about the data.
_PUBLICATION_GRACE_DAYS = 5


def _month_is_settled(month: str, now: pd.Timestamp | None = None) -> bool:
    """True once `month` has ended long enough ago that upstream should have it."""
    now = now or pd.Timestamp.now(tz="UTC")
    first = pd.Timestamp(f"{month}-01", tz="UTC")
    return now >= first + pd.offsets.MonthBegin(1) + pd.Timedelta(days=_PUBLICATION_GRACE_DAYS)


def _is_not_found(exc: BaseException) -> bool:
    """Whether `exc` is upstream saying the file does not exist."""
    resp = getattr(exc, "response", None)
    return getattr(resp, "status_code", None) in (403, 404)


def _cache_month(path: Path, df: pd.DataFrame | None, month: str, *,
                 transient: bool = False, now: pd.Timestamp | None = None) -> None:
    """Persist a fetched month, caching an *absence* only when it is durable.

    An empty parquet is a permanent 'nothing here' marker: once written, the
    month is never requested again. That is right for a month the archive will
    never have, and wrong in two cases that used to be written anyway --

    - the month has not been published yet (every run of the console asks for
      the current month, gets nothing, and used to mask it forever: when the
      archive did publish it, those symbols silently kept the hole while
      others filled, leaving a panel of mixed vintage);
    - the fetch failed transiently, where a single timeout would have masked a
      month that exists.

    Both now leave no marker, so the month is retried on the next run.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if df is not None and not df.empty:
        df.to_parquet(path)
        return
    if transient or not _month_is_settled(month, now):
        return
    pd.DataFrame().to_parquet(path)


def _try_fetch(build) -> tuple[pd.DataFrame | None, bool]:
    """Run `build`, returning (frame_or_None, transient_failure)."""
    try:
        return build(), False
    except TransientFetchError:
        return None, True
    except Exception:
        # Unexpected shape of failure: treat as transient rather than cache an
        # absence we cannot justify.
        return None, True


def _fetch_kline_month(symbol: str, interval: str, month: str, market: Market) -> pd.DataFrame | None:
    """Fetch one month, treating a failed download as 'not published'.

    Deliberately no HEAD probe first: it doubled the request count for every
    month fetched, and over a 45-symbol panel that was the difference between
    minutes and hours. A month that does not exist simply fails the GET, which
    costs one request instead of two.
    """
    url = f"{BASE}/{market.prefix}/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{month}.zip"
    try:
        payload = net.get(url, timeout=300)
    except Exception as e:
        if _is_not_found(e):
            return None
        raise TransientFetchError(f"{symbol} {interval} {month}: {e}") from e
    df = _read_zip_csv(payload)
    df.columns = KLINE_COLS[: len(df.columns)]
    df.index = _to_utc(df["open_time"])
    df.index.name = "ts"
    out = df[[c for c in KEEP if c in df.columns]].astype("float64")
    if "count" in out:
        out["count"] = out["count"].astype("int64")
    return out[~out.index.duplicated(keep="first")].sort_index()


def _fetch_funding_month(symbol: str, month: str) -> pd.DataFrame | None:
    url = f"{BASE}/futures/um/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{month}.zip"
    try:
        payload = net.get(url, timeout=120)
    except Exception as e:
        if _is_not_found(e):
            return None
        raise TransientFetchError(f"{symbol} fundingRate {month}: {e}") from e
    df = _read_zip_csv(payload)
    df.columns = ["calc_time", "funding_interval_hours", "funding_rate"][: len(df.columns)]
    df.index = _to_utc(df["calc_time"])
    df.index.name = "ts"
    return df[["funding_rate", "funding_interval_hours"]].astype("float64").sort_index()


def _cached(path: Path, build, month: str) -> pd.DataFrame | None:
    """Return a cached month, else build it and cache what may be cached.

    A month that genuinely does not exist upstream is cached as an empty marker
    file so repeated runs do not re-issue the request. An unpublished or
    transiently failed month is not marked -- see _cache_month.
    """
    if path.exists():
        df = pd.read_parquet(path)
        return None if df.empty else df
    df, transient = _try_fetch(build)
    _cache_month(path, df, month, transient=transient)
    return None if df is not None and df.empty else df


def load_klines(
    symbol: str,
    interval: str,
    start: str,
    end: str,
    market: Market = SPOT,
    verbose: bool = False,
    months: list[str] | None = None,
) -> pd.DataFrame:
    """OHLCV for [start, end), UTC-indexed, one row per bar.

    Months absent upstream (before listing, after delisting) are skipped silently;
    the caller sees a shorter frame rather than an error.

    `months` restricts the fetch to a known-published set -- `universe` already
    enumerates these once per symbol, so passing them avoids issuing a request
    for every month a coin did not trade. On a delisted coin that is most of the
    calendar.
    """
    wanted = _months(start, end)
    if months is not None:
        allowed = set(months)
        wanted = [m for m in wanted if m in allowed]

    # Download the uncached months concurrently. These are thousands of small
    # independent files, so the build is latency-bound rather than
    # bandwidth-bound and threads help enormously; each month writes its own
    # parquet, so there is no shared mutable state to guard.
    def _path(m: str) -> Path:
        return ROOT / market.kind / symbol / interval / f"{m}.parquet"

    missing = [m for m in wanted if not _path(m).exists()]
    if missing:
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(_fetch_kline_month, symbol, interval, m, market): m
                       for m in missing}
            for fut in as_completed(futures):
                m = futures[fut]
                df, transient = None, False
                try:
                    df = fut.result()
                except TransientFetchError:
                    transient = True
                except Exception:
                    transient = True
                _cache_month(_path(m), df, m, transient=transient)

    frames = []
    for m in wanted:
        df = _cached(_path(m), lambda m=m: _fetch_kline_month(symbol, interval, m, market), m)
        if verbose:
            print(f"  {symbol} {interval} {m}: {0 if df is None else len(df)} bars")
        if df is not None:
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=KEEP)
    out = pd.concat(frames).sort_index()
    out = out[~out.index.duplicated(keep="first")]
    return out.loc[(out.index >= pd.Timestamp(start, tz="UTC")) & (out.index < pd.Timestamp(end, tz="UTC"))]


def load_funding(symbol: str, start: str, end: str, verbose: bool = False) -> pd.DataFrame:
    """Realised funding rates for a USD-M perp. Cost the docs never mention."""
    wanted = _months(start, end)

    def _path(m: str) -> Path:
        return ROOT / "funding" / symbol / f"{m}.parquet"

    # Same concurrency as klines: a 45-symbol panel is ~3500 small files, and
    # fetching them one at a time is latency-bound rather than bandwidth-bound.
    missing = [m for m in wanted if not _path(m).exists()]
    if missing:
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(_fetch_funding_month, symbol, m): m for m in missing}
            for fut in as_completed(futures):
                m = futures[fut]
                df, transient = None, False
                try:
                    df = fut.result()
                except TransientFetchError:
                    transient = True
                except Exception:
                    transient = True
                _cache_month(_path(m), df, m, transient=transient)

    frames = []
    for m in wanted:
        df = _cached(_path(m), lambda m=m: _fetch_funding_month(symbol, m), m)
        if verbose:
            print(f"  {symbol} funding {m}: {0 if df is None else len(df)} rows")
        if df is not None:
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["funding_rate", "funding_interval_hours"])
    out = pd.concat(frames).sort_index()
    return out.loc[(out.index >= pd.Timestamp(start, tz="UTC")) & (out.index < pd.Timestamp(end, tz="UTC"))]


def first_listed_month(symbol: str, interval: str, market: Market = SPOT) -> str | None:
    """Probe forward from 2017-08 for the first month present upstream."""
    for m in _months("2017-08-01", date.today().isoformat()):
        url = f"{BASE}/{market.prefix}/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{m}.zip"
        if net.exists(url):
            return m
    return None
