"""Run the crypto study's own momentum specification on cross-asset ETFs.

PRE-REGISTERED, and deliberately not re-tuned: 30-day lookback, vol-scaled,
20% target vol -- the exact parameters the crypto work used. Changing them here
would turn a genuine out-of-sample test of the method into another search. The
only things that change are the instruments and the costs.

Why this is worth running: the crypto universe has an effective breadth of 1.77
(25 names correlating at 0.55), while these 23 ETFs correlate at 0.19 for an
effective breadth of 4.51. If skill scales as sqrt(breadth), the same per-bet
edge should produce about 1.6x the information ratio here, with no new signal.

Costs are charged at the *crypto* rates -- 5bp fee, 2bp slippage -- which are
several times what liquid ETFs actually cost. If the result survives being
charged too much, it is not an artefact of optimistic execution assumptions.

The in/out split is real: 2005-2015 and 2016-2026, roughly a decade each. The
crypto study never had that -- six years total is why its SPA p was 0.44.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signal_or_noise import evaluate, portfolio, signals, tradfi

ROOT = Path(__file__).resolve().parent.parent
TRADING_DAYS = 252.0      # not 365: these markets close at weekends
RF = 0.043
SPLIT = "2016-01-01"


def metrics(r: pd.Series, label: str) -> dict:
    r = r.dropna()
    ann = r.mean() * TRADING_DAYS
    vol = r.std() * np.sqrt(TRADING_DAYS)
    eq = (1 + r).cumprod()
    dd = float((eq / eq.cummax() - 1).min())
    sh = ann / vol if vol else float("nan")
    print(f"{label:30s} ann {ann*100:6.2f}%  vol {vol*100:5.1f}%  "
          f"Sharpe {sh:5.2f}  Sharpe(rf) {(ann-RF)/vol:5.2f}  maxDD {dd*100:6.1f}%  n={len(r):,}")
    return {"ann": ann, "vol": vol, "sharpe": sh, "sharpe_rf": (ann - RF) / vol, "dd": dd}


def main() -> int:
    bars = tradfi.load_panel()
    closes = tradfi.closes(bars)
    # Business days only, and require a real price: forward-filling a holiday
    # would invent a trading day the strategy could not have traded.
    closes = closes[closes.notna().sum(axis=1) >= 15].sort_index()
    rets = closes.pct_change()
    print(f"panel: {closes.shape[1]} instruments, {len(closes):,} days, "
          f"{closes.index[0].date()} -> {closes.index[-1].date()}\n")

    costs = portfolio.Costs(taker_fee=0.0005, slippage=0.0002, apply_funding=False)
    sig = signals.tsmom(closes, lookback=30, vol_window=30, scale="vol")
    sig = signals.vol_target(sig, rets, target_vol=0.20, window=30)
    res = portfolio.backtest(sig, closes, funding=None, costs=costs)
    r = res.returns

    print("=== the same 30-day momentum spec, cross-asset ===")
    full = metrics(r, "cross-asset momentum")
    is_ = metrics(r.loc[:SPLIT], "  in-sample  2005-2015")
    oos = metrics(r.loc[SPLIT:], "  OUT-OF-SAMPLE 2016-2026")

    print("\n=== benchmarks, same period ===")
    spy = rets["SPY"].dropna()
    metrics(spy, "SPY buy & hold")
    bal = (0.6 * rets["SPY"] + 0.4 * rets["IEF"]).dropna()
    metrics(bal, "60/40 SPY/IEF")
    metrics(spy.loc[SPLIT:], "  SPY, OOS period only")

    print("\n=== does it survive the project's own tests? ===")
    d = evaluate.deflated_sharpe(r, n_trials=50, periods=TRADING_DAYS)
    print(f"Deflated Sharpe (50 cumulative trials): {d['dsr']:.3f}")
    d_oos = evaluate.deflated_sharpe(r.loc[SPLIT:], n_trials=50, periods=TRADING_DAYS)
    print(f"  on the out-of-sample decade only    : {d_oos['dsr']:.3f}")
    spa = evaluate.hansen_spa(pd.DataFrame({"xasset_mom": r}), spy.reindex(r.index).fillna(0.0))
    print(f"Hansen SPA vs SPY buy & hold          : p = {spa.get('spa_p'):.3f}")

    C = rets.dropna(how="any").corr(); n = len(C)
    rho = (C.values.sum() - n) / (n * (n - 1))
    print(f"\neffective breadth: {n/(1+(n-1)*rho):.2f} bets from {n} instruments "
          f"(avg corr {rho:+.3f}); crypto was 1.77 from 25 at +0.546")

    pd.DataFrame({"xasset_mom": r}).to_csv(ROOT / "reports" / "crossasset_returns.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
