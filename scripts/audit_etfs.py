#!/usr/bin/env python3
"""Run the audit on five real, live, publicly-traded alternative funds.

    python scripts/audit_etfs.py

Every verdict in FINDINGS up to section 22 is about this project's own work or
about published paper portfolios. Neither answers the question a buyer asks
first: does the tool DISCRIMINATE on real records, or does it just say no to
everything? A verifier that rejects every input is a wall, not a product.

So: five managed-futures and momentum ETFs, real money, real fees, real
execution, audited from their adjusted daily closes. Each is audited twice --
standalone, and on its excess over SPY, because the detection floor tests
distinguishability from ZERO and that is the easy question.

Writes one report per fund to docs/audit/ and prints the table. The reports have
no index of their own; `scripts/build_library.py` lists them, reading their
names from FUNDS below so the library cannot fall out of step with this file.
Tiingo's free and Power tiers are personal-use only; a paid audit built on this
data needs their Commercial plan.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from signal_or_noise import tradfi
import build_audit

FUNDS = {
    "DBMF": "iMGP DBi Managed Futures Strategy ETF",
    "MTUM": "iShares MSCI USA Momentum Factor ETF",
    "QMOM": "Alpha Architect U.S. Quantitative Momentum ETF",
    "KMLM": "KFA Mount Lucas Managed Futures Index Strategy ETF",
    "CTA": "Simplify Managed Futures Strategy ETF",
}
BENCH = "SPY"
OUT = ROOT / "docs" / "audit"


def monthly(symbol: str) -> pd.Series:
    px = tradfi.load_daily(symbol, start="2000-01-01")["close"]
    return px.resample("ME").last().pct_change().dropna()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    bench = monthly(BENCH)
    rows = []
    for sym, full in FUNDS.items():
        r = monthly(sym)
        d = build_audit.measure(r, f"{sym} — {full}", 1,
                                f"Tiingo adjusted daily close, {sym}",
                                benchmark=bench, benchmark_name=BENCH)
        path = OUT / f"{sym}.html"
        path.write_text(build_audit.render(d), encoding="utf-8")
        rows.append(d)

    hdr = (f"{'':5s} {'mo':>4s} {'yrs':>5s} {'ret':>7s} {'vol':>6s} {'SR':>7s} "
           f"{'desm':>7s} {'floor':>6s} {'need':>7s} | {'beta':>5s} "
           f"{'bSR':>6s} {'exSR':>7s} {'exNeed':>8s}")
    print(hdr); print("-" * len(hdr))
    for d in rows:
        sym = d["name"].split(" ")[0]
        need = ("inf" if not np.isfinite(d["excess_years_needed"])
                else f"{d['excess_years_needed']:.0f}y")
        print(f"{sym:5s} {d['months']:4d} {d['years']:5.1f} "
              f"{d['ann_return']*100:+6.1f}% {d['ann_vol']*100:5.1f}% "
              f"{d['sharpe_raw']:+7.3f} {d['sharpe_desmoothed']:+7.3f} "
              f"{d['floor']:6.3f} {d['years_needed']:6.1f}y | "
              f"{d['beta']:+5.2f} {d['benchmark_sharpe']:+6.3f} "
              f"{d['excess_sharpe']:+7.3f} {need:>8s}")
    print()
    for d in rows:
        sym = d["name"].split(" ")[0]
        print(f"  {sym:5s} standalone {d['verdict']:<16s} "
              f"vs {BENCH} {d['excess_verdict']}")

    passes = sum(v["verdict"] == "ESTABLISHED" for v in rows)
    ex_passes = sum(v["excess_verdict"] == "ESTABLISHED" for v in rows)
    print(f"\n{passes} of {len(rows)} clear the floor standalone; "
          f"{ex_passes} of {len(rows)} clear it against {BENCH}.")
    print(f"reports: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
