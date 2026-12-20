"""Assemble every result produced by the harness into one summary.

Reads only the CSVs the other scripts write, so the report is reproducible from
artefacts rather than from anything held in memory, and re-running it after a
longer sweep updates every number consistently.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

R = Path("reports")


def _rule(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def claims() -> None:
    f = R / "claims_4h.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    _rule("DOC 1 -- mechanical claims vs block-bootstrap surrogates (BH-FDR corrected)")
    print(f"{d.asset.nunique()} assets, {len(d)} configurations, "
          f"{int(d.significant.sum())} significant after correction\n")
    g = (d.groupby("claim")
           .agg(n=("observed", "size"), obs=("observed", "median"),
                null=("null_mean", "median"), z=("z", "median"),
                n_sig=("significant", "sum"))
           .round(3))
    print(g.to_string())

    fib = d[d.claim.str.startswith("C6")]
    worse = int((fib.z > 0).sum())
    print(f"\nFibonacci clustering: {worse}/{len(fib)} configurations sit FURTHER from "
          f"Fib levels than surrogates (positive z = worse than random).")


def grid() -> None:
    f = R / "grid.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    _rule("DOC 2 -- grid strategy vs its controls (BTC, 1m execution, 2021-2024)")
    for exp in d.exposure.unique():
        s = d[d.exposure == exp]
        e = s[s.label == "elliott"].pnl.to_numpy()
        r = s[s.label == "random"].pnl.to_numpy()
        rng = np.random.default_rng(0)
        boot = np.array([rng.choice(e, len(e)).mean() - rng.choice(r, len(r)).mean()
                         for _ in range(5000)])
        p = 2 * min((boot >= 0).mean(), (boot <= 0).mean())
        print(f"\n  exposure = {exp}   (n = {len(e)} deployments each)")
        print(f"    Elliott bounds : mean {e.mean():9.1f}   median {np.median(e):9.1f}")
        print(f"    Random bounds  : mean {r.mean():9.1f}   median {np.median(r):9.1f}")
        print(f"    difference {e.mean() - r.mean():9.1f}   bootstrap p = {p:.3f}"
              f"  -> {'no detectable edge from Elliott' if p > 0.05 else 'significant'}")

    e = d[(d.exposure == "cash_only") & (d.label == "elliott")]
    print(f"\n  Doc-2 specific, cash_only:")
    print(f"    1.23 extension take-profit reached : {(e.exit == 'take_profit').mean():.1%}"
          f" of {len(e)} deployments")
    print(f"    stopped out                        : {(e.exit == 'stop').mean():.1%}")
    print(f"    drawdown exceeded stated 1% risk   : {(e.max_dd > e.risk_budget).mean():.1%}")
    p = d[(d.exposure == "prestocked") & (d.label == "elliott")]
    if len(p):
        print(f"    same under prestocked exposure     : "
              f"{(p.max_dd > p.risk_budget).mean():.1%}")

    g = R / "grid_regime.csv"
    if g.exists():
        dg = pd.read_csv(g)
        ge = dg[dg.label == "elliott"]
        gr = dg[dg.label == "random"]
        print(f"\n  Regime-gated (deploy only when trailing variance ratio < 1):")
        print(f"    Elliott : n={len(ge):4d}  mean {ge.pnl.mean():9.1f}  median {ge.pnl.median():9.1f}")
        print(f"    Random  : n={len(gr):4d}  mean {gr.pnl.mean():9.1f}  median {gr.pnl.median():9.1f}")


def strategies() -> None:
    f = R / "strategies.csv"
    if not f.exists():
        print("\n(strategy results not yet generated)")
        return
    d = pd.read_csv(f, index_col=0)
    _rule("UPGRADES -- literature-backed signals vs vol-adjusted buy-and-hold")
    cols = [c for c in ["ann_return", "ann_vol", "sharpe", "sharpe_is", "sharpe_oos",
                        "max_dd", "turnover", "dsr", "t_stat"] if c in d.columns]
    bm = d[d.index.str.startswith("BM_")]
    st = d[~d.index.str.startswith("BM_")]
    print("\nTop 12 strategies by full-sample Sharpe:")
    print(st.sort_values("sharpe", ascending=False)[cols].head(12).round(3).to_string())
    print("\nBenchmarks:")
    print(bm[cols].round(3).to_string())
    if "BM_btc_voltgt" in d.index:
        bar = d.loc["BM_btc_voltgt", "sharpe"]
        win = st[(st.sharpe > bar) & (st.get("dsr", 0) > 0.95)]
        print(f"\nBeating vol-adjusted BTC B&H (Sharpe {bar:.3f}) AND clearing DSR>0.95: {len(win)}")
        if len(win):
            print(win[cols].round(3).to_string())


def main() -> int:
    claims()
    grid()
    strategies()
    _rule("PROVENANCE")
    for f in sorted(R.glob("*.csv")):
        print(f"  {f}  ({sum(1 for _ in open(f)) - 1} rows)")
    print("\nAll numbers reproducible via scripts/run_claims.py, run_grid.py, run_strategies.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
