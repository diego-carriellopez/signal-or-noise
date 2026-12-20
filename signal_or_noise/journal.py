"""Decision journal and decay detector.

The most transferable result of the audit was not any single strategy. It was
that mean in-sample Sharpe across 42 variants was 0.540 and mean out-of-sample
was 0.214 -- a 60% decay -- with PBO at 0.607. Backtests degrade, and the
degradation is invisible from inside a backtest.

This module is that finding made operational. Every brief the tool produces is
recorded before its outcome is known, paper fills are marked daily, and realised
performance is compared against the backtest's own out-of-sample expectation
(Sharpe 0.482) with a bootstrap band around it. When live results sit
persistently below the band, the tool says so.

The record is append-only JSONL. Recording the decision *before* the outcome is
the entire point: a journal that could be edited afterwards would measure your
memory rather than your decisions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import evaluate

JOURNAL = Path(__file__).resolve().parent.parent / "data" / "journal.jsonl"

# The backtest's out-of-sample expectation for the strategy the tool runs.
# Source: reports/strategies.csv, S4_voltgt_S1_tsmom_30_vol, OOS from 2023-07.
EXPECTED_OOS_SHARPE = 0.482
EXPECTED_MAX_DD = -0.395


@dataclass
class Entry:
    date: str
    equity: float
    conviction: float
    gross: float
    net: float
    portfolio_vol: float
    positions: dict          # symbol -> weight
    prices: dict             # symbol -> mark at recording time
    funding: dict            # symbol -> daily funding at recording time
    note: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def record(entry: Entry, path: Path = JOURNAL) -> None:
    """Append one day's decision. Same-day re-records replace, never duplicate."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [r for r in load_raw(path) if r.get("date") != entry.date]
    rows.append(entry.as_dict())
    rows.sort(key=lambda r: r["date"])
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def load_raw(path: Path = JOURNAL) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


def from_book(bk, note: str = "") -> Entry:
    live_pos = [p for p in bk.positions if abs(p.weight) > 1e-9]
    return Entry(
        date=pd.Timestamp(bk.asof).strftime("%Y-%m-%d"),
        equity=bk.equity,
        conviction=bk.conviction,
        gross=bk.gross,
        net=bk.net,
        portfolio_vol=bk.portfolio_vol,
        positions={p.symbol: p.weight for p in live_pos},
        prices={p.symbol: p.price for p in live_pos},
        funding={p.symbol: p.funding_daily for p in live_pos},
        note=note,
    )


def paper_returns(
    path: Path = JOURNAL,
    taker_fee: float = 0.0005,
    slippage: float = 0.0002,
) -> pd.Series:
    """Daily paper P&L implied by the recorded decisions.

    Charges the same costs as `portfolio.backtest` -- trading on the change in
    weights, funding on the weights actually held -- so live and simulated
    accounting stay comparable. Without that, a live curve would look better than
    its own backtest purely by omitting costs.
    """
    rows = load_raw(path)
    if len(rows) < 2:
        return pd.Series(dtype=float)

    out, prev_w = {}, {}
    for a, b in zip(rows, rows[1:]):
        held = a.get("positions", {})
        pa, pb = a.get("prices", {}), b.get("prices", {})

        gross_ret = 0.0
        for sym, w in held.items():
            p0, p1 = pa.get(sym), pb.get(sym)
            if p0 and p1 and np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                gross_ret += w * (p1 / p0 - 1.0)

        turnover = sum(
            abs(held.get(s, 0.0) - prev_w.get(s, 0.0))
            for s in set(held) | set(prev_w)
        )
        trade_cost = turnover * (taker_fee + slippage)

        # A long pays positive funding.
        fund = sum(w * a.get("funding", {}).get(s, 0.0) for s, w in held.items())

        out[pd.Timestamp(b["date"], tz="UTC")] = gross_ret - trade_cost - fund
        prev_w = held

    return pd.Series(out).sort_index()


def decay_report(path: Path = JOURNAL, min_days: int = 20) -> dict:
    """Compare realised performance against the backtest's OOS expectation.

    The band is a stationary-bootstrap confidence interval on the *live* Sharpe,
    not a point estimate. Twenty days of trading cannot distinguish a Sharpe of
    0.5 from one of -0.5, and reporting a bare number would invite exactly the
    over-reading this whole project has been arguing against.
    """
    r = paper_returns(path)
    n = int(r.notna().sum())
    base = {
        "days": n,
        "expected_oos_sharpe": EXPECTED_OOS_SHARPE,
        "expected_max_dd": EXPECTED_MAX_DD,
        "status": "insufficient data",
        "live_sharpe": float("nan"),
        "ci_low": float("nan"),
        "ci_high": float("nan"),
        "cum_return": float("nan"),
        "max_dd": float("nan"),
    }
    if n < min_days:
        base["message"] = (
            f"{n} of {min_days} days recorded. A Sharpe estimate on fewer is noise -- "
            f"the band would span both signs."
        )
        return base

    live_sr = evaluate.sharpe(r, periods=365.0)
    eq = (1 + r.fillna(0)).cumprod()
    dd = float((eq / eq.cummax() - 1).min())

    rng = np.random.default_rng(0)
    arr = r.dropna().to_numpy()
    draws = [
        evaluate.sharpe(arr[rng.integers(0, arr.size, arr.size)], 365.0)
        for _ in range(2000)
    ]
    lo, hi = float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))

    if hi < EXPECTED_OOS_SHARPE:
        status = "below expectation"
        msg = (f"Live Sharpe {live_sr:.2f} (95% CI {lo:.2f} to {hi:.2f}) sits entirely below the "
               f"backtest's {EXPECTED_OOS_SHARPE:.2f}. This is what the 60% decay looks like from "
               f"the inside. Reduce conviction or stop.")
    elif lo > EXPECTED_OOS_SHARPE:
        status = "above expectation"
        msg = (f"Live Sharpe {live_sr:.2f} (95% CI {lo:.2f} to {hi:.2f}) exceeds the backtest. "
               f"Pleasant, but {n} days is a short sample -- do not raise size on it.")
    else:
        status = "consistent"
        msg = (f"Live Sharpe {live_sr:.2f} (95% CI {lo:.2f} to {hi:.2f}) is statistically "
               f"indistinguishable from the backtest's {EXPECTED_OOS_SHARPE:.2f}.")

    if dd < EXPECTED_MAX_DD:
        msg += (f" Drawdown {dd:.1%} has exceeded the backtest's worst ({EXPECTED_MAX_DD:.1%}).")

    base.update({
        "status": status, "message": msg, "live_sharpe": live_sr,
        "ci_low": lo, "ci_high": hi, "max_dd": dd,
        "cum_return": float(eq.iloc[-1] - 1.0),
    })
    return base


def equity_curve(path: Path = JOURNAL) -> pd.Series:
    r = paper_returns(path)
    return (1 + r.fillna(0)).cumprod() if len(r) else pd.Series(dtype=float)
