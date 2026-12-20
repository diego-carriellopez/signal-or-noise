"""Point-in-time panel construction for USD-M perpetuals.

Two biases kill crypto panel studies, and both are avoided here deliberately.

**Survivorship.** Building a universe from the symbols trading *today* silently
drops everything that died -- and in crypto what dies is what collapsed, so the
surviving panel is a filtered sample of winners. Momentum measured on it looks
far better than it was. The `data.binance.vision` archive lists 986 USD-M symbols
against 524 currently trading, so the delisted 460 are recoverable and are kept
for the periods they actually traded.

**Look-ahead in selection.** Ranking by full-sample liquidity and then
backtesting on the top names uses knowledge of which coins would become liquid.
`select_at` therefore ranks on a *trailing* window ending at the rebalance date
and nothing after it.

The candidate pool is capped by history length rather than by size, so a coin
that was liquid in 2021 and worthless by 2024 stays in for 2021.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import pandas as pd

from . import data, net

S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
CACHE = Path(__file__).resolve().parent.parent / "data" / "_universe"

# Dated/quarterly contracts carry an expiry suffix (e.g. BTCUSDT_240329). They
# are separate listings of an underlying already in the panel and would
# double-count it in a cross-sectional rank.
#
# Note this matches the *symbol*, not the base asset. An earlier version stripped
# the USDT suffix and then excluded BTC/ETH/BNB -- which are base assets, so it
# silently dropped the three largest coins and left an altcoin-only panel with a
# mislabelled "BTC buy-and-hold" benchmark.
_EXCLUDE = re.compile(r"_")


def all_symbols(market: str = "futures/um") -> list[str]:
    """Every symbol that ever had monthly kline data, delisted ones included.

    The listing MUST be paginated. S3 caps a response at 1000 keys and sets
    `IsTruncated`; a single unpaginated request silently returns an alphabetical
    prefix of the archive and nothing to say it did so. When this code was
    written the USD-M archive held 986 symbols, so one page covered it and the
    bug was invisible. The archive has since passed 1000 and the first page now
    stops inside the U's -- dropping XRPUSDT and every V-Z symbol from the
    universe, which is a survivorship bias of exactly the kind this module
    exists to avoid.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / f"symbols_{market.replace('/', '_')}.txt"
    if cache.exists():
        return cache.read_text(encoding="utf-8").split()

    prefix = f"data/{market}/monthly/klines/"
    pat = re.compile(rf"<Prefix>{re.escape(prefix)}([A-Z0-9_]+)/</Prefix>")
    syms: set[str] = set()
    token = None
    while True:
        url = f"{S3}?list-type=2&delimiter=/&prefix={prefix}&max-keys=1000"
        if token:
            url += f"&continuation-token={quote(token, safe='')}"
        xml = net.get(url, timeout=120).decode()
        syms.update(pat.findall(xml))
        if not re.search(r"<IsTruncated>\s*true\s*</IsTruncated>", xml, re.I):
            break
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            # Truncated but no token to continue with: fail loudly rather than
            # hand back a partial universe that looks complete.
            raise RuntimeError(
                f"{market} listing truncated at {len(syms)} symbols with no "
                "NextContinuationToken; refusing to return a partial universe"
            )
        token = m.group(1)

    out = sorted(syms)
    cache.write_text("\n".join(out), encoding="utf-8")
    return out


def usdt_perps() -> list[str]:
    """USDT-quoted perpetuals only, one listing per underlying."""
    return [s for s in all_symbols()
            if s.endswith("USDT") and not _EXCLUDE.search(s)]


def available_months(symbol: str, interval: str = "1d", market: str = "futures/um") -> list[str]:
    """Months present upstream for a symbol, from one listing request.

    Cheap enough to run across the whole symbol list: it establishes each coin's
    real trading window without downloading any bars.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / f"{market.replace('/', '_')}_{symbol}_{interval}.txt"
    if cache.exists():
        txt = cache.read_text(encoding="utf-8").strip()
        return txt.split() if txt else []
    prefix = f"data/{market}/monthly/klines/{symbol}/{interval}/"
    xml = net.get(f"{S3}?list-type=2&prefix={prefix}&max-keys=1000", timeout=120).decode()
    months = sorted(set(re.findall(rf"{re.escape(symbol)}-{interval}-(\d{{4}}-\d{{2}})\.zip", xml)))
    cache.write_text("\n".join(months), encoding="utf-8")
    return months


@dataclass
class Panel:
    symbols: list[str]
    first_month: dict[str, str]
    bars: dict[str, pd.DataFrame]

    def dollar_volume(self) -> pd.DataFrame:
        """Daily quote volume per symbol, aligned on a common index."""
        return pd.DataFrame({s: d["quote_volume"] for s, d in self.bars.items()}).sort_index()

    def closes(self) -> pd.DataFrame:
        return pd.DataFrame({s: d["close"] for s, d in self.bars.items()}).sort_index()


def build(
    start: str = "2019-01-01",
    end: str = "2026-09-01",
    max_symbols: int = 45,
    min_months: int = 24,
    listed_before: str = "2023-01",
    interval: str = "1d",
    verbose: bool = True,
) -> Panel:
    """Candidate pool: USDT perps with enough history to span IS and OOS.

    `listed_before` keeps only coins that existed before the out-of-sample split,
    so a strategy is never credited with trading something that had not launched.
    Ranking inside the pool happens later and point-in-time, in `select_at`.
    """
    cands = []
    for s in usdt_perps():
        months = available_months(s, interval)
        if len(months) >= min_months and months[0] <= listed_before:
            cands.append((s, months[0], len(months)))

    # Longest history first: a proxy for established markets that does not peek
    # at returns or at end-of-sample size.
    cands.sort(key=lambda t: (t[1], -t[2]))
    chosen = cands[:max_symbols]
    if verbose:
        print(f"candidates: {len(cands)}  chosen: {len(chosen)}")

    bars, first = {}, {}
    for s, m0, n in chosen:
        # Pass the already-enumerated month list so the loader never requests a
        # month the coin did not trade -- for a delisted name that is most of
        # the calendar, and probing it dominated the build time.
        df = data.load_klines(s, interval, start, end, market=data.UM,
                              months=available_months(s, interval))
        if len(df) < min_months * 25:
            continue
        bars[s] = df
        first[s] = m0
        if verbose:
            print(f"  {s:16s} {m0}  {len(df):5d} bars")
    return Panel(sorted(bars), first, bars)


def select_at(
    panel: Panel, date: pd.Timestamp, top_n: int = 25, lookback: int = 30
) -> list[str]:
    """The `top_n` most liquid symbols as of `date`, using only prior data.

    Uses median rather than mean trailing dollar volume: crypto volume is
    spiky, and a single listing-day or liquidation-cascade print would otherwise
    promote an illiquid coin into the panel for a month.
    """
    dv = panel.dollar_volume()
    window = dv.loc[(dv.index <= date) & (dv.index > date - pd.Timedelta(days=lookback))]
    if window.empty:
        return []
    med = window.median(axis=0, skipna=True).dropna()
    # Require the coin to have traded on most of the window, not just recently.
    coverage = window.notna().mean(axis=0)
    med = med[coverage >= 0.8]
    return list(med.sort_values(ascending=False).head(top_n).index)
