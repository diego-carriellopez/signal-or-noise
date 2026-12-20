#!/usr/bin/env python3
"""The five funds of section 22 are survivors. Here is what they survived.

    python scripts/survivorship.py
    python scripts/survivorship.py --refresh

Section 22 audits five live funds at a trial count of ONE, described there as
"the most generous reading available". Generous is doing a lot of work in that
sentence, and this script measures how much.

A fund you can buy today has already passed through a filter: it did not close.
Tiingo publishes first and last trading dates for every instrument it covers,
including delisted ones, so the filter is measurable rather than assumed. And
because the detection floor rises with the trial count, the question "how many
strategies were tried?" has a dual that needs no guessing at all: **how many
trials would this verdict survive?**

That number is `verify.breaking_trial_count`, and it separates records that an
audit at one trial cannot tell apart.

Tiingo's coverage of delistings begins in 2010, so funds that died before then
are absent and pre-2010 cohorts are reported but not quoted.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from signal_or_noise import tradfi, verify
import build_audit

FUNDS = ["MTUM", "DBMF", "QMOM", "KMLM", "CTA"]
PPY = 12.0


def monthly(sym: str) -> pd.Series:
    px = tradfi.load_daily(sym, start="2000-01-01")["close"]
    return px.resample("ME").last().pct_change().dropna()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args(argv)

    g = tradfi.etf_survival(refresh=a.refresh)
    sound = g[~g.truncated]
    print(f"US-listed ETFs, Tiingo coverage through {g.attrs['as_of'].date()}")
    print(f"delisting coverage begins {tradfi.COVERAGE_BEGINS}; earlier "
          f"cohorts shown but not quoted\n")
    show = g.loc[2007:2024].copy()
    show["survival"] = (show.survival * 100).round(1)
    print(show.to_string())

    tot_l, tot_d = int(sound.launched.sum()), int(sound.dead.sum())
    print(f"\nsince {tradfi.COVERAGE_BEGINS[:4]}: {tot_l:,} ETFs launched, "
          f"{tot_d:,} already delisted ({tot_d / tot_l:.0%})")

    print(f"\n{'=' * 78}")
    print("What the five audited funds survived, and what their verdicts can take")
    print("=" * 78)
    print(f"{'fund':6s} {'born':>5s} {'cohort':>7s} {'dead':>5s} {'surv':>6s} "
          f"{'desm SR':>8s} {'verdict @1 trial':>17s} {'breaks at':>10s}")
    for sym in FUNDS:
        px = tradfi.load_daily(sym, start="2000-01-01")
        born = px.index[0].year
        d = build_audit.measure(monthly(sym), sym, 1, "Tiingo")
        row = g.loc[born] if born in g.index else None
        bk = d["breaks_at"]
        print(f"{sym:6s} {born:5d} "
              f"{int(row.launched) if row is not None else 0:7d} "
              f"{int(row.dead) if row is not None else 0:5d} "
              f"{row.survival * 100 if row is not None else float('nan'):5.0f}% "
              f"{d['sharpe_desmoothed']:+8.3f} {d['verdict']:>17s} "
              f"{'--' if bk is None else f'{bk:,}':>10s}")

    print(f"\n{'-' * 78}")
    print("For scale, on records whose answer the literature has settled:")
    for label, yrs, sr in [("UMD, 66y to 1992", 66.0, 0.537),
                           ("AQR TSMOM, 27y to 2011", 27.0, 1.306)]:
        bk = verify.breaking_trial_count(yrs, sr)
        print(f"  {label:26s} Sharpe {sr:+.3f}  breaks at {bk:,}")
    print("\n66 years of UMD breaks at 10 trials; 27 years of TSMOM survives\n"
          "past 16,000. Length is not what makes a record robust -- the size\n"
          "of the effect is -- and an audit at one trial hides the difference.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
