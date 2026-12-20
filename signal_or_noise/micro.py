"""Market microstructure from Binance aggTrades: can we be paid to make markets?

Every strategy this project tested tries to PREDICT. Market making does not --
it sells liquidity and is paid a spread for the inventory risk. That is a
different category of edge, and the one category an individual is sometimes
said to be able to reach, so it deserved a test rather than an opinion.

WHY aggTrades IS ENOUGH, AND WHERE IT IS NOT
--------------------------------------------
The archive publishes no `bookTicker` for USD-M futures, so there is no quoted
best bid/ask history. But aggTrades carries `is_buyer_maker`, which is the TRUE
side of every print:

    is_buyer_maker = true   the resting order was a BUY -> printed at the BID
    is_buyer_maker = false  the resting order was a SELL -> printed at the ASK

So the touch can be reconstructed from trades alone, and every print is a fill
some maker actually received. That is better than the usual academic position,
where the sign has to be guessed with a Lee-Ready rule.

What it does NOT give is queue position, and that turns out to decide the whole
question -- see `by_size`.

THE DECOMPOSITION
-----------------
For a maker filled at price p when the mid was m, with mid m' a short time later:

    effective half-spread = side * (p  - m )   what you capture at the fill
    adverse selection     = side * (m' - m )   how far it moves against you
    realized half-spread  = side * (p  - m')   what you actually KEEP

WARNING -- `eff` IS A TAUTOLOGY HERE AND CARRIES NO INFORMATION.
Because the touch is reconstructed FROM the prints, the ask on a print at the
ask IS that print's price, so side*(p-m) collapses to (ask-bid)/2 identically,
to machine precision, for every fill. It can never be negative and it says
nothing about makers. `adv` and `real` are measurements; `eff` is the
reconstructed half-spread wearing a different name. Reported only so the three
columns add up. Verified in tests/test_micro.py.

where side is +1 if the maker sold (print at the ask) and -1 if the maker
bought (print at the bid). Fees come out of the realized half-spread, not the
effective one -- quoting a wide spread is worth nothing if the mid follows you.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import net

BASE = "https://data.binance.vision/data/futures/um/daily/aggTrades"
ROOT = Path(__file__).resolve().parent.parent / "data" / "micro"

# Binance USD-M futures, VIP 0. Maker is what a liquidity provider pays; taker
# is here only to price the cost of flattening inventory aggressively.
MAKER_FEE_BP = 2.0
TAKER_FEE_BP = 5.0

AGG_COLS = ["agg_trade_id", "price", "quantity", "first_trade_id",
            "last_trade_id", "transact_time", "is_buyer_maker"]


@dataclass(frozen=True)
class Day:
    """One symbol-day of reconstructed microstructure."""

    symbol: str
    date: str
    trades: int
    notional_usd: float
    price: float
    tick: float
    tick_bp: float
    spread_ticks: float
    share_one_tick: float


def fetch_day(symbol: str, date: str) -> pd.DataFrame | None:
    """Raw aggTrades for one symbol-day, or None if the archive lacks it.

    Deliberately NOT cached: a single day of BTCUSDT is ~12 MB zipped and the
    panel would be tens of gigabytes. The derived summary is what gets kept.
    """
    url = f"{BASE}/{symbol}/{symbol}-aggTrades-{date}.zip"
    try:
        payload = net.get(url, timeout=300)
    except Exception:
        return None
    import io
    import zipfile

    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        name = z.namelist()[0]
        with z.open(name) as fh:
            df = pd.read_csv(fh)
    if df.empty:
        return None
    # Older archive days ship without a header row.
    if "price" not in df.columns:
        df = pd.read_csv(io.BytesIO(payload), names=AGG_COLS, compression="zip")
    return df.sort_values("transact_time").reset_index(drop=True)


def touch(df: pd.DataFrame) -> dict:
    """Reconstruct bid, ask, mid and maker side from signed prints."""
    at_bid = df["is_buyer_maker"].astype(str).str.lower().eq("true").to_numpy()
    px = df["price"].to_numpy(float)
    bid = pd.Series(np.where(at_bid, px, np.nan)).ffill().to_numpy()
    ask = pd.Series(np.where(~at_bid, px, np.nan)).ffill().to_numpy()
    mid = (bid + ask) / 2.0
    # ONE-SIDED CENSOR: dropping ask < bid removes exactly the fills where the
    # reconstructed spread -- and therefore `eff` -- would have been negative.
    # It is 2-3% of prints on real data and ~35% on sign-shuffled data, so it
    # flatters any statistic built on `eff`. The rate is returned so callers
    # can report it rather than discover it.
    valid = ~np.isnan(mid) & (ask >= bid)
    # A maker SELLS into a print at the ask and BUYS into a print at the bid.
    side = np.where(at_bid, -1.0, +1.0)
    return {"price": px, "bid": bid, "ask": ask, "mid": mid,
            "valid": valid, "side": side,
            "censored": float(np.mean(~valid)),
            "qty": df["quantity"].to_numpy(float),
            "ts": df["transact_time"].to_numpy(np.int64)}


def tick_size(px: np.ndarray) -> float:
    """Smallest recurring price increment, robust to float noise.

    Matters because a spread one tick wide is a FLOOR, not an opportunity: no
    one can quote inside it, so fills are allocated by queue position instead
    of by price.
    """
    uniq = np.unique(px.astype(float))
    if uniq.size < 2:
        return float("nan")
    d = np.diff(uniq)
    d = d[d > 0]
    if d.size == 0:
        return float("nan")
    return float(np.round(np.percentile(d, 1), 10))


def summarise(symbol: str, date: str, df: pd.DataFrame) -> Day:
    t = touch(df)
    tick = tick_size(t["price"])
    med = float(np.median(t["price"]))
    sp = (t["ask"] - t["bid"])[t["valid"]]
    # Round before comparing: sp/tick on exact multiples lands on 1.0000001
    # as often as 1.0, which silently undercounts the tick floor.
    sp_ticks = (np.round(sp / tick, 3) if tick and np.isfinite(tick)
                else np.full_like(sp, np.nan))
    return Day(symbol=symbol, date=date, trades=len(df),
               notional_usd=float((t["price"] * t["qty"]).sum()),
               price=med, tick=tick,
               tick_bp=float(tick / med * 1e4) if med else float("nan"),
               spread_ticks=float(np.nanmedian(sp_ticks)),
               share_one_tick=float(np.nanmean(sp_ticks <= 1.0)))


def decompose(df: pd.DataFrame, horizon_s: int = 10) -> pd.DataFrame:
    """Per-fill effective / adverse-selection / realized half-spreads, in bp."""
    t = touch(df)
    mid, side, ts = t["mid"], t["side"], t["ts"]
    fut = np.clip(np.searchsorted(ts, ts + horizon_s * 1000, side="left"),
                  0, len(df) - 1)
    ok = t["valid"] & (fut > np.arange(len(df)))
    eff = side * (t["price"] - mid) / mid * 1e4
    adv = side * (mid[fut] - mid) / mid * 1e4
    return pd.DataFrame({"eff": eff[ok], "adv": adv[ok],
                         "real": (eff - adv)[ok],
                         "notional": (t["price"] * t["qty"])[ok]})


def by_size(d: pd.DataFrame, buckets: int = 5) -> pd.DataFrame:
    """The decomposition split by the size of the aggressive order.

    This is the question that decides whether a slow participant can do this.
    A maker at the FRONT of the queue is filled by the next print of any size.
    A maker at the BACK is filled only once the queue ahead of them drains,
    which takes a large aggressive order -- so their fills are drawn from the
    large end of the distribution, not the average.

    The smallest bucket is therefore a proxy for front-of-queue economics and
    the largest for back-of-queue. If the two differ in SIGN, queue position
    is the business, and latency buys queue position.
    """
    q = pd.qcut(d["notional"], buckets, labels=False, duplicates="drop")
    g = d.assign(q=q).groupby("q")
    out = g.agg(fills=("eff", "size"), median_usd=("notional", "median"),
                usd=("notional", "sum"),
                eff=("eff", "mean"), adv=("adv", "mean"), real=("real", "mean"))
    # Notional-weighted realized spread. THIS is the one that corresponds to
    # money: an equal-weighted mean over prints gives a $0.63 print the same
    # vote as a $312 print, and on real data that reverses the sign of the
    # whole day. Both are reported so the gap is visible rather than implicit.
    out["real_usd"] = g.apply(
        lambda x: np.average(x["real"], weights=x["notional"]),
        include_groups=False)
    out["net"] = out["real"] - MAKER_FEE_BP
    out["net_usd"] = out["real_usd"] - MAKER_FEE_BP
    out["pnl_usd"] = out["net_usd"] / 1e4 * out["usd"]
    return out


def day_pnl(d: pd.DataFrame, maker_fee_bp: float = MAKER_FEE_BP) -> dict:
    """Notional-weighted economics for a whole symbol-day.

    The number a P&L statement would show, as opposed to the average over
    prints. Reported because the two disagree in sign on real data.
    """
    w = d["notional"]
    real_usd = float(np.average(d["real"], weights=w))
    return {"fills": len(d), "usd": float(w.sum()),
            "real_eq": float(d["real"].mean()),
            "real_usd": real_usd,
            "net_eq": float(d["real"].mean()) - maker_fee_bp,
            "net_usd": real_usd - maker_fee_bp,
            "pnl_usd": (real_usd - maker_fee_bp) / 1e4 * float(w.sum())}
