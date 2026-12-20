"""12-month time-series momentum on cross-asset ETFs. PRE-REGISTERED.

Why this test exists
--------------------
The 30-day spec lost -1.21%/yr here (Sharpe -0.33), stably across both
decades. The diagnosis: 30 days is the crypto horizon. In traditional
assets ~1 month is the *reversal* horizon, and momentum lives at ~12
months. Moskowitz-Ooi-Pedersen (2012), already in this project's
references, specifies 12-month time-series momentum on exactly this kind
of cross-asset futures universe.

So this is not "try horizons until one works". It is one alternative
specification, named in advance by prior published theory rather than
selected from results.

WHAT CHANGES, EXACTLY ONE THING
-------------------------------
  lookback: 30 -> 252 trading days.
Unchanged: vol_window 30, target_vol 0.20, taker_fee 5bp, slippage 2bp,
the 23 instruments, the 2016-01-01 in/out split, and no skip-month
(MOP's TSMOM spec has none; adding one would be a second knob).

PRE-REGISTERED DECISION RULE -- fixed before the numbers are seen
-----------------------------------------------------------------
PASS, worth building on, requires ALL THREE:
  1. out-of-sample (2016-2026) Sharpe(rf) > 0
  2. Deflated Sharpe on the OOS decade >= 0.95
  3. Hansen SPA vs 60/40 SPY/IEF, p < 0.05
INCONCLUSIVE: OOS Sharpe > 0 but (2) or (3) fails. Report as a positive
  sign with no statistical support. NO further horizon is tested.
FAIL: OOS Sharpe(rf) <= 0. The method does not transfer out of crypto.

I am running lookback=252 and nothing else. If this fails, the honest
conclusion is about the method, not about finding a third horizon.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signal_or_noise import evaluate, portfolio, signals, tradfi

ROOT = Path(__file__).resolve().parent.parent
TRADING_DAYS = 252.0
RF = 0.043
SPLIT = "2016-01-01"
LOOKBACK = 252          # the one changed parameter


def metrics(r: pd.Series, label: str) -> dict:
    r = r.dropna()
    ann = r.mean() * TRADING_DAYS
    vol = r.std() * np.sqrt(TRADING_DAYS)
    eq = (1 + r).cumprod()
    dd = float((eq / eq.cummax() - 1).min())
    sh = ann / vol if vol else float("nan")
    srf = (ann - RF) / vol if vol else float("nan")
    print(f"{label:30s} ann {ann*100:6.2f}%  vol {vol*100:5.1f}%  "
          f"Sharpe {sh:5.2f}  Sharpe(rf) {srf:5.2f}  maxDD {dd*100:6.1f}%  n={len(r):,}")
    return {"ann": ann, "vol": vol, "sharpe": sh, "sharpe_rf": srf, "dd": dd}


def main() -> int:
    print(__doc__.split("PRE-REGISTERED DECISION RULE")[1].split("-----\n")[1].strip())
    print("\n" + "=" * 72 + "\n")

    bars = tradfi.load_panel()
    closes = tradfi.closes(bars)
    closes = closes[closes.notna().sum(axis=1) >= 15].sort_index()
    rets = closes.pct_change()
    print(f"panel: {closes.shape[1]} instruments, {len(closes):,} days, "
          f"{closes.index[0].date()} -> {closes.index[-1].date()}")
    print(f"lookback {LOOKBACK} trading days (~12 months), vol_window 30, "
          f"target vol 20%, fees 5bp + 2bp\n")

    costs = portfolio.Costs(taker_fee=0.0005, slippage=0.0002, apply_funding=False)
    sig = signals.tsmom(closes, lookback=LOOKBACK, vol_window=30, scale="vol")
    sig = signals.vol_target(sig, rets, target_vol=0.20, window=30)
    res = portfolio.backtest(sig, closes, funding=None, costs=costs)
    r = res.returns

    print("=== 12-month momentum, cross-asset ===")
    full = metrics(r, "cross-asset momentum 12m")
    is_ = metrics(r.loc[:SPLIT], "  in-sample  2006-2015")
    oos = metrics(r.loc[SPLIT:], "  OUT-OF-SAMPLE 2016-2026")

    print("\n=== benchmarks, same period ===")
    spy = rets["SPY"].dropna()
    metrics(spy, "SPY buy & hold")
    bal = (0.6 * rets["SPY"] + 0.4 * rets["IEF"]).dropna()
    metrics(bal, "60/40 SPY/IEF")
    metrics(bal.loc[SPLIT:], "  60/40, OOS period only")

    print("\n=== reference: the 30-day spec that failed ===")
    sig30 = signals.tsmom(closes, lookback=30, vol_window=30, scale="vol")
    sig30 = signals.vol_target(sig30, rets, target_vol=0.20, window=30)
    r30 = portfolio.backtest(sig30, closes, funding=None, costs=costs).returns
    metrics(r30, "cross-asset momentum 30d")

    print("\n=== the project's own tests ===")
    d = evaluate.deflated_sharpe(r, n_trials=51, periods=TRADING_DAYS)
    print(f"Deflated Sharpe (51 cumulative trials): {d['dsr']:.3f}")
    d_oos = evaluate.deflated_sharpe(r.loc[SPLIT:], n_trials=51, periods=TRADING_DAYS)
    print(f"  on the out-of-sample decade only    : {d_oos['dsr']:.3f}")
    spa_b = evaluate.hansen_spa(pd.DataFrame({"xasset_12m": r}),
                                bal.reindex(r.index).fillna(0.0))
    print(f"Hansen SPA vs 60/40                   : p = {spa_b.get('spa_p'):.3f}")
    spa_s = evaluate.hansen_spa(pd.DataFrame({"xasset_12m": r}),
                                spy.reindex(r.index).fillna(0.0))
    print(f"Hansen SPA vs SPY buy & hold          : p = {spa_s.get('spa_p'):.3f}")

    print("\n=== PRE-REGISTERED VERDICT ===")
    c1 = oos["sharpe_rf"] > 0
    c2 = d_oos["dsr"] >= 0.95
    c3 = (spa_b.get("spa_p") or 1.0) < 0.05
    print(f"  1. OOS Sharpe(rf) > 0          : {oos['sharpe_rf']:+.2f}   {'PASS' if c1 else 'FAIL'}")
    print(f"  2. OOS Deflated Sharpe >= 0.95 : {d_oos['dsr']:.3f}   {'PASS' if c2 else 'FAIL'}")
    print(f"  3. SPA vs 60/40 p < 0.05       : {(spa_b.get('spa_p') or float('nan')):.3f}   {'PASS' if c3 else 'FAIL'}")
    verdict = "PASS" if (c1 and c2 and c3) else ("INCONCLUSIVE" if c1 else "FAIL")
    print(f"  => {verdict}")

    print("\n=== addendum: cash accounting and leverage arithmetic ===")
    gross = res.positions.abs().sum(axis=1).reindex(r.index).fillna(0.0)
    print(f"mean gross exposure {gross.mean()*100:.1f}% of equity "
          f"(median {gross.median()*100:.1f}%)")
    # The crypto agent gained +3.13%/yr from crediting idle cash. That fix does
    # NOT transfer: this book is ~95% invested, so there is almost no idle cash.
    # The 3.6% vol comes from long/short netting, not from unused capital.
    idle = (1.0 - gross).clip(lower=0.0)
    metrics(r + idle * RF / TRADING_DAYS, "+ interest on idle cash")

    # Could leverage rescue a positive-but-tiny edge? No: the unlevered return
    # is below cash, so financing amplifies the shortfall rather than the edge.
    a0 = r.dropna().mean() * TRADING_DAYS
    v0 = r.dropna().std() * np.sqrt(TRADING_DAYS)
    for target in (0.11, 0.19):
        k = target / v0
        borrow = max(0.0, k * gross.mean() - 1.0)
        net = a0 * k - borrow * (RF + 0.01)
        print(f"  levered {k:4.1f}x to {target*100:4.1f}% vol: gross {a0*k*100:6.2f}%"
              f"  less borrow {borrow:4.2f}x @5.3% = {borrow*(RF+0.01)*100:5.2f}%"
              f"  => net {net*100:6.2f}%/yr")

    pd.DataFrame({"xasset_12m": r, "xasset_30d": r30}).to_csv(
        ROOT / "reports" / "crossasset_12m_returns.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
