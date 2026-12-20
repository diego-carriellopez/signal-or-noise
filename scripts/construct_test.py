"""Layer 4: does correlation-aware sizing beat volatility-only sizing?

PRE-REGISTERED, with the reasoning fixed before any result was computed.

THE HYPOTHESIS, and why it is theory rather than a search
---------------------------------------------------------
The book sizes each name by its own signal and its own volatility and never
looks at how the names move together. Measured consequence (FINDINGS.md s.2):
25 perpetuals correlating at +0.546 carry an effective breadth of 1.77 -- the
book holds 25 positions and the risk of under two.

The fundamental law says IR = IC * sqrt(breadth). Breadth is therefore half the
equation, and raising effective breadth should raise the information ratio with
NO change to the signal. That is a prediction from theory about a quantity this
project has already measured, not a parameter being tuned.

  PRIMARY   risk_parity (equal risk contribution). Correlation-aware, needs no
            return forecast. Pre-declared as primary BEFORE running.
  SECONDARY min_variance. The textbook answer, included because it is expected
            to CONCENTRATE and so to lower effective breadth -- a prediction
            that can embarrass the hypothesis if it comes out the other way.
  BASELINE  inverse_vol, which is what the book effectively does today.

DECISION RULE, fixed in advance
-------------------------------
risk_parity passes only if ALL of:
  1. effective breadth rises versus inverse_vol
  2. net Sharpe rises versus inverse_vol
  3. the Sharpe gain survives Benjamini-Hochberg across every method and
     period reported here -- three methods times three periods is a search and
     is corrected as one family
  4. the sign of the gain holds in BOTH halves of the sample

POINT-IN-TIME
Covariance is estimated on a trailing 120-day window, shifted one day, so the
weights for day t use only returns observed through t-1. Shrinkage intensity is
estimated inside each window, never once over the whole sample.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signal_or_noise import audit, construct, portfolio, signals, stats

ROOT = Path(__file__).resolve().parent.parent
PANEL = ROOT / "data" / "_universe" / "panel_1d.pkl"
TOP_N = 25
COV_WINDOW = 120
ANNUAL = 365.0
SPLIT = "2025-07-01"


def build_signal(closes: pd.DataFrame) -> pd.DataFrame:
    """The live strategy's signal, unchanged: 30-day momentum, vol-scaled."""
    rets = closes.pct_change(fill_method=None)
    sig = signals.tsmom(closes, lookback=30, vol_window=30, scale="vol")
    return signals.vol_target(sig, rets, target_vol=0.20, window=30)


def top_n_directions(sig: pd.DataFrame, n: int) -> pd.DataFrame:
    """Keep the n strongest names each day; directions only, magnitudes dropped."""
    rank = sig.abs().rank(axis=1, ascending=False, method="first")
    keep = rank <= n
    return np.sign(sig).where(keep, 0.0).fillna(0.0)


def weights_for(method: str, dirs: pd.DataFrame, rets: pd.DataFrame,
                gross: float) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Day-by-day weights from a construction method, plus both breadth measures."""
    fn = construct.METHODS[method]
    out = pd.DataFrame(0.0, index=dirs.index, columns=dirs.columns)
    bets = pd.Series(np.nan, index=dirs.index)
    cbets = pd.Series(np.nan, index=dirs.index)
    dates = dirs.index
    for i, d in enumerate(dates):
        if i < COV_WINDOW:
            continue
        signs = dirs.loc[d]
        active = signs[signs != 0].index
        if len(active) < 3:
            continue
        # Strictly trailing: window ends at the PREVIOUS day.
        win = rets[active].iloc[i - COV_WINDOW:i].dropna(axis=1, thresh=int(COV_WINDOW * 0.8))
        if win.shape[1] < 3:
            continue
        try:
            cov = construct.shrunk_covariance(win, min_periods=60)
        except ValueError:
            continue
        w = fn(signs.reindex(cov.index).fillna(0.0), cov)
        out.loc[d, cov.index] = (w * gross).values
        bets.loc[d] = construct.effective_bets(w, cov)
        cbets.loc[d] = construct.avg_correlation_bets(cov)
    return out, bets, cbets


def main() -> int:
    print(__doc__.strip())
    print("\n" + "=" * 78)

    panel = pickle.loads(PANEL.read_bytes())
    closes = panel.closes().sort_index()
    rets = closes.pct_change(fill_method=None)
    sig = build_signal(closes)
    dirs = top_n_directions(sig, TOP_N)

    # Compare every method at the SAME gross exposure, so this measures sizing
    # within a fixed risk budget rather than leverage.
    #
    # Use the LIVE BOOK's measured gross, not the raw signal's. The vol-targeted
    # signal implies about 3.0x gross before the shrinkage the live book applies;
    # running the comparison there produced 167% annualised volatility and made
    # the cost burden unrepresentative, since costs scale with gross times
    # turnover. 0.2736 is what the book actually carries (risk.py, 153 weekly
    # books).
    base_gross = 0.2736
    print(f"\npanel {closes.shape[1]} symbols, {closes.index[0].date()} -> "
          f"{closes.index[-1].date()}; top {TOP_N} each day")
    print(f"gross exposure held at {base_gross:.3f} for every method "
          f"(the live book's median)")
    print(f"covariance: trailing {COV_WINDOW}d, shifted 1d, Ledoit-Wolf shrunk per window")

    costs = portfolio.Costs(taker_fee=0.0005, slippage=0.0002, apply_funding=False)
    rows, curves = [], {}
    for method in construct.METHODS:
        w, bets, cbets = weights_for(method, dirs, rets, base_gross)
        res = portfolio.backtest(w, closes, funding=None, costs=costs, max_gross=10.0)
        r = res.returns.dropna()
        curves[method] = r
        for label, seg in (("full", r), ("1st half", r.loc[:SPLIT]), ("2nd half", r.loc[SPLIT:])):
            seg = seg.dropna()
            if len(seg) < 60:
                continue
            sd = seg.std()
            rows.append({
                "method": method, "period": label, "n": len(seg),
                "ann": seg.mean() * ANNUAL,
                "vol": sd * np.sqrt(ANNUAL),
                "sharpe": seg.mean() / sd * np.sqrt(ANNUAL) if sd > 0 else np.nan,
                "eff_bets": float(bets.reindex(seg.index).mean()),
                "corr_bets": float(cbets.reindex(seg.index).mean()),
                "turnover": float(res.turnover.reindex(seg.index).mean() * ANNUAL),
            })

    df = pd.DataFrame(rows)
    print("\n" + "=" * 78)
    print("RESULTS\n")
    show = df.copy()
    show["ann"] = (show["ann"] * 100).map("{:+6.2f}%".format)
    show["vol"] = (show["vol"] * 100).map("{:5.1f}%".format)
    show["sharpe"] = show["sharpe"].map("{:+5.2f}".format)
    show["eff_bets"] = show["eff_bets"].map("{:5.2f}".format)
    show["corr_bets"] = show["corr_bets"].map("{:5.2f}".format)
    show["turnover"] = (show["turnover"] * 100).map("{:,.0f}%".format)
    print(show.to_string(index=False))

    # Paired test of the Sharpe gain, per method and period, against baseline.
    print("\n" + "=" * 78)
    print("IS THE GAIN REAL? paired difference vs inverse_vol, BH-FDR as one family\n")
    base = curves["inverse_vol"]
    tests = []
    for method in construct.METHODS:
        if method == "inverse_vol":
            continue
        d_all = (curves[method] - base).dropna()
        for label, seg in (("full", d_all), ("1st half", d_all.loc[:SPLIT]),
                           ("2nd half", d_all.loc[SPLIT:])):
            seg = seg.dropna()
            if len(seg) < 60:
                continue
            m, t, n = audit.newey_west_t(seg, lags=5)
            p = audit.block_bootstrap_p(seg, block=20)
            tests.append({"method": method, "period": label, "n": n,
                          "excess_ann": m * ANNUAL, "t": t, "p": p})
    td = pd.DataFrame(tests)
    rej, adj = stats.benjamini_hochberg(td["p"].to_numpy(), alpha=0.05)
    td["p_adj"], td["significant"] = adj, rej
    out = td.copy()
    out["excess_ann"] = (out["excess_ann"] * 100).map("{:+6.2f}%".format)
    out["t"] = out["t"].map("{:+5.2f}".format)
    out["p"] = out["p"].map("{:.3f}".format)
    out["p_adj"] = out["p_adj"].map("{:.3f}".format)
    print(out.to_string(index=False))
    print(f"\n{len(td)} tests in the family; {int(td['significant'].sum())} significant "
          f"after correction.")

    # Pre-registered verdict for the primary method.
    print("\n" + "=" * 78)
    print("PRE-REGISTERED VERDICT -- primary method: risk_parity\n")
    f = df[(df.method == "risk_parity") & (df.period == "full")].iloc[0]
    b = df[(df.method == "inverse_vol") & (df.period == "full")].iloc[0]
    rp = td[(td.method == "risk_parity") & (td.period == "full")].iloc[0]
    halves = td[(td.method == "risk_parity") & (td.period != "full")]
    c1 = f.eff_bets > b.eff_bets
    c2 = f.sharpe > b.sharpe
    c3 = bool(rp.significant)
    c4 = bool((halves.excess_ann > 0).all()) and len(halves) == 2
    print(f"  1. effective breadth rises    : {b.eff_bets:.2f} -> {f.eff_bets:.2f}"
          f"   {'PASS' if c1 else 'FAIL'}")
    print(f"  2. net Sharpe rises           : {b.sharpe:+.2f} -> {f.sharpe:+.2f}"
          f"   {'PASS' if c2 else 'FAIL'}")
    print(f"  3. survives BH-FDR            : p_adj {rp.p_adj:.3f}"
          f"   {'PASS' if c3 else 'FAIL'}")
    print(f"  4. sign holds in both halves  : "
          f"{', '.join(f'{h.period} {h.excess_ann*100:+.2f}%' for _, h in halves.iterrows())}"
          f"   {'PASS' if c4 else 'FAIL'}")
    verdict = "PASS" if all((c1, c2, c3, c4)) else ("PARTIAL" if c1 and c2 else "FAIL")
    print(f"  => risk_parity: {verdict}")

    df.to_csv(ROOT / "reports" / "construct.csv", index=False)
    td.to_csv(ROOT / "reports" / "construct_tests.csv", index=False)
    print(f"\nwrote reports/construct.csv and reports/construct_tests.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
