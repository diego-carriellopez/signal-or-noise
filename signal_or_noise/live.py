"""Current market state: the cached archive stitched to a live REST tail.

`data.py` reads data.binance.vision, which publishes monthly and therefore lags
by up to a month -- fine for research, useless for a decision you make today. So
the live series is the archive (bulk, already cached, fast) with a REST tail from
fapi.binance.com joined onto the end.

Two hazards, both verified against real data rather than assumed:

**The partial bar.** The REST endpoint returns the bar currently forming. On a
daily interval that is today's bar, and its close moves all day. Feed it to a
30-day momentum and the signal drifts hour to hour, so the number on screen is
not the number the backtest measured and two people looking at the same dashboard
at different times see different books. Every series returned here therefore ends
on the last *complete* bar, and `latest_price` exists separately for when you
genuinely want the live tick.

**The seam.** Archive and REST overlap rather than abut -- measured on BTCUSDT
2026-08-27: archive through 07-31, REST from 07-29, three shared bars agreeing to
a maximum close difference of exactly 0.0. The overlap is the check that the two
sources agree; a *gap* between them would mean silently missing bars, so that
raises instead of interpolating.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import data, net

FAPI = "https://fapi.binance.com/fapi/v1"

# Bar length in minutes, for deciding whether the final bar has closed.
_INTERVAL_MINUTES = {
    "1m": 1, "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "2h": 120, "4h": 240, "6h": 360, "12h": 720,
    "1d": 1440,
}


class LiveDataError(RuntimeError):
    """Raised when the live and archive series cannot be joined safely."""


@dataclass
class _Cache:
    ttl: float = 60.0
    store: dict = field(default_factory=dict)

    def get(self, key):
        hit = self.store.get(key)
        if hit and (time.time() - hit[0]) < self.ttl:
            return hit[1]
        return None

    def put(self, key, value):
        self.store[key] = (time.time(), value)
        return value

    def clear(self):
        self.store.clear()


_CACHE = _Cache()


def _rest_klines(symbol: str, interval: str, limit: int = 500) -> pd.DataFrame:
    url = f"{FAPI}/klines?symbol={symbol}&interval={interval}&limit={min(limit, 1500)}"
    raw = json.loads(net.get(url, timeout=30))
    if not raw:
        return pd.DataFrame(columns=data.KEEP)
    idx = pd.to_datetime([r[0] for r in raw], unit="ms", utc=True)
    out = pd.DataFrame(
        {
            "open": [float(r[1]) for r in raw],
            "high": [float(r[2]) for r in raw],
            "low": [float(r[3]) for r in raw],
            "close": [float(r[4]) for r in raw],
            "volume": [float(r[5]) for r in raw],
            "quote_volume": [float(r[7]) for r in raw],
            "count": [int(r[8]) for r in raw],
        },
        index=idx,
    )
    out.index.name = "ts"
    return out


def drop_partial(df: pd.DataFrame, interval: str, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Truncate to the last bar that has definitely closed.

    A bar opening at `t` closes at `t + interval`. If that moment has not passed,
    the bar is still forming and is dropped -- including it would let the same
    query return different signals minutes apart.
    """
    if df.empty:
        return df
    minutes = _INTERVAL_MINUTES.get(interval)
    if minutes is None:
        raise ValueError(f"unknown interval {interval!r}")
    now = now or pd.Timestamp.now(tz="UTC")
    closes_at = df.index + pd.Timedelta(minutes=minutes)
    return df.loc[closes_at <= now]


def stitch(archive: pd.DataFrame, rest: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Join the archive to the REST tail, requiring them to overlap.

    The archive wins on shared bars: it is the same data the backtest ran on, so
    preferring it keeps live and historical numbers identical by construction.
    """
    if archive.empty:
        return rest.sort_index()
    if rest.empty:
        return archive.sort_index()

    overlap = archive.index.intersection(rest.index)
    if len(overlap) == 0:
        minutes = _INTERVAL_MINUTES[interval]
        gap = (rest.index.min() - archive.index.max()) / pd.Timedelta(minutes=minutes)
        if gap > 1:
            raise LiveDataError(
                f"archive ends {archive.index.max()} and live starts {rest.index.min()}: "
                f"{gap:.0f} bars missing between them. Refusing to interpolate -- "
                f"run the archive fetch first."
            )
    else:
        drift = float((archive.loc[overlap, "close"] - rest.loc[overlap, "close"]).abs().max())
        rel = drift / float(archive.loc[overlap, "close"].abs().max() or 1.0)
        if rel > 1e-3:
            raise LiveDataError(
                f"archive and live disagree by {drift:.6g} ({rel:.2%}) on {len(overlap)} "
                f"overlapping bars; refusing to stitch inconsistent sources."
            )

    tail = rest.loc[~rest.index.isin(archive.index)]
    return pd.concat([archive, tail]).sort_index()


def series(
    symbol: str,
    interval: str = "1d",
    lookback_days: int = 400,
    market: data.Market = data.UM,
    now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Complete-bar OHLCV for `symbol`, current as of the last closed bar."""
    key = ("series", symbol, interval, lookback_days, market.kind)
    hit = _CACHE.get(key)
    if hit is not None:
        return hit

    end = (now or pd.Timestamp.now(tz="UTC")) + pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=lookback_days + 40)
    archive = data.load_klines(
        symbol, interval, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"), market=market
    )
    rest = _rest_klines(symbol, interval, limit=1500)
    joined = drop_partial(stitch(archive, rest, interval), interval, now=now)
    return _CACHE.put(key, joined)


def panel(
    symbols: list[str],
    interval: str = "1d",
    lookback_days: int = 400,
    now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Aligned close panel across `symbols`, complete bars only."""
    cols = {}
    for s in symbols:
        try:
            df = series(s, interval, lookback_days, now=now)
        except Exception:
            continue
        if len(df):
            cols[s] = df["close"]
    if not cols:
        return pd.DataFrame()
    return pd.DataFrame(cols).sort_index()


def ohlc_panel(
    symbols: list[str], interval: str = "1d", lookback_days: int = 400,
    now: pd.Timestamp | None = None,
) -> dict[str, pd.DataFrame]:
    out = {}
    for s in symbols:
        try:
            df = series(s, interval, lookback_days, now=now)
        except Exception:
            continue
        if len(df):
            out[s] = df
    return out


def current_funding() -> pd.DataFrame:
    """Current funding rate and mark price for every USD-M symbol, one request.

    `premiumIndex` without a symbol returns the whole board, so refreshing a
    45-coin book costs one call rather than 45.

    `lastFundingRate` is the rate for the *interval in progress*. It is charged
    per settlement (every 8h on most symbols), so `funding_daily` below scales it
    to a daily figure -- averaging instead of summing would understate the cost by
    the number of settlements per day.
    """
    hit = _CACHE.get("funding")
    if hit is not None:
        return hit
    raw = json.loads(net.get(f"{FAPI}/premiumIndex", timeout=30))
    rows = []
    for r in raw:
        try:
            rows.append({
                "symbol": r["symbol"],
                "mark": float(r["markPrice"]),
                "funding": float(r["lastFundingRate"]),
                "next_funding": pd.to_datetime(int(r["nextFundingTime"]), unit="ms", utc=True),
            })
        except (KeyError, TypeError, ValueError):
            continue
    df = pd.DataFrame(rows).set_index("symbol") if rows else pd.DataFrame()
    if not df.empty:
        df["funding_daily"] = df["funding"] * 3.0
        df["funding_annual"] = df["funding_daily"] * 365.0
    return _CACHE.put("funding", df)


def latest_price(symbol: str) -> float:
    """Live mark price -- for display and notional conversion, never for signals."""
    f = current_funding()
    if not f.empty and symbol in f.index:
        return float(f.loc[symbol, "mark"])
    raw = json.loads(net.get(f"{FAPI}/ticker/price?symbol={symbol}", timeout=20))
    return float(raw["price"])


def liquidity(symbols: list[str] | None = None) -> pd.Series:
    """24h quote volume per symbol, for a live liquidity sanity check."""
    hit = _CACHE.get("liquidity")
    if hit is None:
        raw = json.loads(net.get(f"{FAPI}/ticker/24hr", timeout=30))
        hit = _CACHE.put(
            "liquidity",
            pd.Series({r["symbol"]: float(r["quoteVolume"]) for r in raw if "quoteVolume" in r}),
        )
    return hit if symbols is None else hit.reindex(symbols)


def clear_cache() -> None:
    _CACHE.clear()
