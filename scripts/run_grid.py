"""Backtest doc 2's grid strategy against its controls.

    python scripts/run_grid.py --asset BTCUSDT --start 2021-01-01 --end 2024-01-01

Structure comes from 4H bars (doc 2 §8 step 1); execution runs on 1m bars,
because at the documents' recommended density the grid spacing is ~0.2% -- far
below a 4H bar's range, so coarser data cannot resolve which levels filled or in
what order.

Every configuration is run against: random width-matched bounds (the control for
"without Fibonacci bounds it's just a casino"), buy-and-hold, and a single limit
entry at 0.618 with identical risk.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signal_or_noise import data, pivots, regime, strategy
from signal_or_noise.grid import Costs, Exposure, PTop, simulate

MAX_HOLD_DAYS = 30


def _window(bars_1m: pd.DataFrame, start_ts, days: int) -> pd.DataFrame:
    end = start_ts + pd.Timedelta(days=days)
    return bars_1m.loc[(bars_1m.index >= start_ts) & (bars_1m.index < end)]


def _regime_gate(h4: pd.DataFrame, q: int = 8, window: int = 500) -> pd.Series:
    """Trailing variance ratio, causal. VR < 1 means returns are reverting --
    the only regime in which a grid has anything to harvest.

    This is the strongest honest version of the course's own idea: keep the grid,
    but only deploy it when the series is actually mean-reverting. If gating on
    the correct regime still does not help, the problem was never the timing.
    """
    r = np.log(h4["close"]).diff()
    return regime.rolling_vr(r, q=q, window=window)


def run(asset: str, start: str, end: str, pct: float, capital: float,
        exposure: Exposure, ptop: PTop, coef: float, maker: float,
        rr_filter: float | None, seed: int, regime_gate: bool = False) -> pd.DataFrame:
    h4 = data.load_klines(asset, "4h", start, end)
    m1 = data.load_klines(asset, "1m", start, end)
    if len(h4) < 200 or len(m1) < 10_000:
        raise SystemExit(f"insufficient data: {len(h4)} 4H bars, {len(m1)} 1m bars")

    piv = pivots.zigzag(h4["high"].to_numpy(), h4["low"].to_numpy(), pct)
    setups = strategy.elliott_setups(h4, piv, ptop)
    controls = strategy.random_setups(h4, setups, seed=seed)

    vr = _regime_gate(h4) if regime_gate else None

    rows = []
    for group in (setups, controls):
        for s in group:
            if rr_filter is not None and not (s.rr >= rr_filter):
                continue
            if vr is not None:
                v = vr.iloc[s.deploy_idx]
                if not (np.isfinite(v) and v < 1.0):
                    continue
            ts = h4.index[s.deploy_idx]
            win = _window(m1, ts, MAX_HOLD_DAYS)
            if len(win) < 100:
                continue
            a = strategy.atr(h4.iloc[max(0, s.deploy_idx - 50) : s.deploy_idx + 1])
            spec, sizing = strategy.build_spec(s, capital, a, maker, coef,
                                               exposure=exposure)
            r = simulate(win, spec, Costs(maker_fee=maker))
            bh = strategy.buy_and_hold(win, spec.capital_total)
            se, se_reason = strategy.single_entry(win, s, sizing["capital_active"], maker)
            rows.append({
                "asset": asset, "label": s.label, "ts": ts, "rr": s.rr,
                "ptop": s.ptop_mode, "exposure": exposure.value,
                "capital_total": spec.capital_total, "n_levels": spec.n_levels,
                "pnl": r.pnl, "realised": r.realised, "inventory_pnl": r.inventory_pnl,
                "fees": r.fees, "n_cycles": r.n_cycles, "exit": r.exit_reason,
                "max_dd": r.max_drawdown, "max_inv": r.max_inventory_value,
                "bh_pnl": bh, "single_pnl": se, "single_exit": se_reason,
                "risk_budget": sizing["R"],
            })
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    def agg(g):
        return pd.Series({
            "n": len(g),
            "total_pnl": g.pnl.sum(),
            "mean_pnl": g.pnl.mean(),
            "median_pnl": g.pnl.median(),
            "win_rate": (g.pnl > 0).mean(),
            "mean_fees": g.fees.mean(),
            "stop_rate": (g.exit == "stop").mean(),
            "tp_rate": (g.exit == "take_profit").mean(),
            "mean_bh": g.bh_pnl.mean(),
            "mean_single": g.single_pnl.mean(),
            "risk_breaches": (g.max_dd > g.risk_budget).mean(),
        })
    return df.groupby("label").apply(agg, include_groups=False).reset_index()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", default="BTCUSDT")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default="2024-01-01")
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--capital", type=float, default=10_000.0)
    ap.add_argument("--exposure", default="both", choices=["cash_only", "prestocked", "both"])
    ap.add_argument("--ptop", default="both", choices=["causal", "oracle", "both"])
    ap.add_argument("--coef", type=float, default=0.2)
    ap.add_argument("--maker", type=float, default=0.0002)
    ap.add_argument("--rr-filter", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--regime-gate", action="store_true",
                    help="only deploy when trailing variance ratio < 1 (mean reverting)")
    ap.add_argument("--out", default="reports/grid.csv")
    args = ap.parse_args()

    exposures = ([Exposure.CASH_ONLY, Exposure.PRESTOCKED] if args.exposure == "both"
                 else [Exposure(args.exposure)])
    ptops = ([PTop.CAUSAL, PTop.ORACLE] if args.ptop == "both" else [PTop(args.ptop)])

    frames = []
    for e in exposures:
        for pt in ptops:
            print(f"\n=== exposure={e.value}  p_top={pt.value} ===", flush=True)
            df = run(args.asset, args.start, args.end, args.threshold, args.capital,
                     e, pt, args.coef, args.maker, args.rr_filter, args.seed,
                     regime_gate=args.regime_gate)
            if df.empty:
                print("  no setups")
                continue
            frames.append(df)
            print(summarise(df).to_string(index=False), flush=True)

    if not frames:
        print("no results")
        return 1
    out = pd.concat(frames)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}  ({len(out)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
