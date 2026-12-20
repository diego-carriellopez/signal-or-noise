#!/usr/bin/env python3
"""Do the "act as a senior quant at <bank>" prompts produce a tradeable edge?

    python scripts/prompt_agents.py
    python scripts/prompt_agents.py --market tradfi

A carousel of such prompts circulates widely. Nine of them were transcribed;
only two ask for anything this project can test, because the rest need
fundamentals, consensus estimates or segment data that none of our sources
carry:

  testable   06 "Citadel-grade technical analysis" -- 10 indicators on OHLCV
             09 "Renaissance-style pattern finder" -- calendar effects
  not here   01 screener, 02 DCF, 04 earnings, 07 dividends, 08 competitive
             (need fundamentals we do not have)
  not a
  signal     03 risk analysis, 05 portfolio build -- portfolio analytics
             rather than a claim about future returns

The measurement is not whether the report reads well. It is the one thing the
prompts never mention: **the list of indicators is a search space, and
whoever picks the best combination has run trials nobody counted.** Prompt 06
alone asks for moving averages, RSI, MACD, Bollinger Bands, Fibonacci levels,
support and resistance, volume and chart patterns. Enumerate the textbook
parameters of just the mechanical ones and the space is 54 rules wide.

So the grid below is declared up front, in full, before anything is run -- the
same discipline sections 7 and 15 use -- and the winner is then priced against
what the best of 54 pure-noise rules would have scored over the same span.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from signal_or_noise import indicators, portfolio, verify

PANEL = ROOT / "data" / "_universe" / "panel_1d.pkl"


def build_grid() -> dict:
    """Every rule, named, declared before a single one is evaluated."""
    g = {}
    I = indicators
    for fast, slow in [(20, 50), (20, 100), (20, 200),
                       (50, 100), (50, 200), (100, 200)]:
        for lo in (False, True):
            tag = "long-only" if lo else "long/short"
            g[f"ma_cross({fast},{slow},{tag})"] = (
                lambda c, f=fast, s=slow, l=lo: I.ma_cross(c, f, s, l))
    for w in (7, 14, 21):
        for low, high in [(20.0, 80.0), (30.0, 70.0), (40.0, 60.0)]:
            g[f"rsi_reversion({w},{low:.0f}/{high:.0f})"] = (
                lambda c, w=w, a=low, b=high: I.rsi_reversion(c, w, a, b))
            g[f"rsi_trend({w},{low:.0f}/{high:.0f})"] = (
                lambda c, w=w, a=low, b=high: I.rsi_trend(c, w, a, b))
    for f, s, sg in [(12, 26, 9), (8, 17, 9), (19, 39, 9)]:
        g[f"macd_cross({f},{s},{sg})"] = (
            lambda c, f=f, s=s, sg=sg: I.macd_cross(c, f, s, sg))
    for w in (10, 20, 50):
        for k in (1.5, 2.0, 2.5):
            g[f"bb_reversion({w},{k})"] = (
                lambda c, w=w, k=k: I.bollinger_reversion(c, w, k))
            g[f"bb_breakout({w},{k})"] = (
                lambda c, w=w, k=k: I.bollinger_breakout(c, w, k))
    for w in (20, 55, 100):
        g[f"donchian({w})"] = lambda c, w=w: I.donchian_breakout(c, w)
    return g


def evaluate(grid: dict, closes: pd.DataFrame, costs) -> pd.DataFrame:
    rows, rets = [], {}
    for name, make in grid.items():
        try:
            sig = make(closes)
        except Exception as e:                       # noqa: BLE001
            rows.append({"rule": name, "sharpe": float("nan"),
                         "note": type(e).__name__})
            continue
        r = portfolio.backtest(sig, closes, costs=costs).returns.dropna()
        if len(r) < 250 or r.std() == 0:
            rows.append({"rule": name, "sharpe": float("nan"), "note": "short"})
            continue
        rets[name] = r
        rows.append({"rule": name, "n": len(r),
                     "sharpe": float(r.mean() / r.std() * np.sqrt(365.0)),
                     "ann_ret": float(r.mean() * 365.0),
                     "note": ""})
    return pd.DataFrame(rows).set_index("rule"), pd.DataFrame(rets)


def calendar_effects(closes: pd.DataFrame) -> pd.DataFrame:
    """Prompt 09: best and worst months, day-of-week patterns.

    12 months plus 7 weekdays is 19 declared tests on one series, and the
    strongest of them is what a report would lead with.
    """
    r = closes.mean(axis=1).pct_change().dropna()
    out = []
    for m in range(1, 13):
        x = r[r.index.month == m]
        if len(x) > 60:
            out.append({"effect": f"month {m:02d}", "n": len(x),
                        "mean_bp": float(x.mean() * 1e4),
                        "t": float(x.mean() / (x.std() / np.sqrt(len(x))))})
    for d, lbl in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]):
        x = r[r.index.dayofweek == d]
        if len(x) > 60:
            out.append({"effect": lbl, "n": len(x),
                        "mean_bp": float(x.mean() * 1e4),
                        "t": float(x.mean() / (x.std() / np.sqrt(len(x))))})
    return pd.DataFrame(out).set_index("effect")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--market", choices=("crypto", "tradfi"), default="crypto")
    ap.add_argument("--free", action="store_true",
                    help="zero costs, to separate the signal from the friction")
    a = ap.parse_args(argv)

    if a.market == "crypto":
        closes = pickle.loads(PANEL.read_bytes()).closes()
        ppy = 365.0
    else:
        from signal_or_noise import tradfi
        bars = tradfi.load_panel()
        closes = tradfi.closes(bars)
        ppy = 252.0
    costs = (portfolio.Costs(0.0, 0.0, False) if a.free
             else portfolio.Costs(0.0005, 0.0002, False))

    grid = build_grid()
    print(f"{a.market}: {closes.shape[0]:,} bars x {closes.shape[1]} symbols, "
          f"{closes.index[0].date()} -> {closes.index[-1].date()}")
    print(f"grid declared up front: {len(grid)} rules, "
          f"{'no costs' if a.free else '7bp round trip'}\n")

    table, rets = evaluate(grid, closes, costs)
    ok = table.dropna(subset=["sharpe"]).sort_values("sharpe", ascending=False)
    print(ok.head(10).to_string(float_format=lambda v: f"{v:9.3f}"))
    print("  ...")
    print(ok.tail(3).to_string(float_format=lambda v: f"{v:9.3f}", header=False))

    n = len(ok)
    years = len(rets) / ppy
    best_name = ok.index[0]
    best = float(ok.sharpe.iloc[0])
    meff = verify.effective_trials(rets)
    bench_raw = verify.selection_benchmark(n, len(rets), ppy)
    bench_eff = verify.selection_benchmark(max(1, int(round(meff))),
                                           len(rets), ppy)

    print(f"\n{'=' * 72}\nWhat the prompt never asks\n{'=' * 72}")
    print(f"  rules evaluated                 {n}")
    print(f"  effective independent trials    {meff:.1f}")
    print(f"  best rule                       {best_name}")
    print(f"  its Sharpe                      {best:+.3f}")
    print(f"  best of {n} pure-noise rules{'':6s} {bench_raw:+.3f}")
    print(f"  best of {int(round(meff))} independent noise rules  {bench_eff:+.3f}")
    print(f"  median rule                     {float(ok.sharpe.median()):+.3f}")
    print(f"  rules with positive Sharpe      {int((ok.sharpe > 0).sum())} of {n}")

    rec = verify.TrackRecord(best_name, years, best, n, ppy,
                             autocorr=float(rets[best_name].autocorr(1)))
    asmt = verify.assess(rec)
    print(f"\n  verdict on the winner, charged for all {n} rules tried:")
    print(f"    de-smoothed Sharpe {asmt.sharpe_corrected:+.3f} against a "
          f"floor of {asmt.mde:.3f}")
    print(f"    -> {asmt.verdict}")
    for why in asmt.reasons:
        print(f"       - {why}")
    bk = verify.breaking_trial_count(years, float(asmt.sharpe_corrected), ppy)
    print(f"    breaks at {'--' if bk is None else f'{bk:,}'} trials")

    print(f"\n{'=' * 72}\nPrompt 09: calendar effects, 19 declared tests\n{'=' * 72}")
    cal = calendar_effects(closes).sort_values("t", ascending=False)
    print(cal.head(4).to_string(float_format=lambda v: f"{v:9.2f}"))
    print("  ...")
    print(cal.tail(2).to_string(float_format=lambda v: f"{v:9.2f}", header=False))
    tmax = float(cal["t"].abs().max())
    k = len(cal)
    print(f"\n  largest |t| over {k} tests        {tmax:.2f}")
    print(f"  Bonferroni threshold at 5%      "
          f"{abs(float(__import__('scipy.stats', fromlist=['norm']).norm.ppf(0.025 / k))):.2f}")
    print(f"  -> {'survives' if tmax > abs(float(__import__('scipy.stats', fromlist=['norm']).norm.ppf(0.025 / k))) else 'does not survive'} "
          f"the correction the report would not apply")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
