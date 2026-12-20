#!/usr/bin/env python3
"""Run THIS project's own momentum signals on a century of independent data.

    python scripts/signals_on_history.py

`scripts/decay_test.py` (FINDINGS 21) tests the published factor returns of
Jegadeesh & Titman and of Moskowitz, Ooi & Pedersen. That answers "does the
phenomenon still exist" and leaves a second question untouched: **is this
project's implementation of it any good?** A null result is consistent with
both "the effect is gone" and "my code is wrong", and section 21 could not tell
them apart.

So this takes `signal_or_noise.signals.tsmom` and `signal_or_noise.signals.xsmom` -- the exact
functions the desk agents of FINDINGS 17-20 are built from, unmodified -- and
runs them on Ken French's 48 industry portfolios, monthly from July 1926. That
is ~1,190 months of 48 assets: a different asset class, a different era, and
roughly fifteen times the history of the crypto panel.

The test has a pass condition that can fail. If these signals cannot find
momentum in US equities over the decades when UMD scored t = +4.3, the problem
is the implementation and every negative result in this file is unsafe. If they
CAN, then the implementation is sound and the null results are about the world.

Two construction notes, both of which would otherwise be invisible:

1. French publishes RETURNS. The signals take prices, so a total-return index
   is cumulated from them. That is exact, not an approximation -- but it means
   the "price" of an industry is a level with no units, which is fine for a
   momentum signal and would be wrong for anything involving a spread.
2. Industries with no firms yet read as NaN (Soda and Hlth are empty for
   decades). They are carried as NaN rather than zero-filled, so an industry
   that does not exist is not a tradeable asset with a flat price.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signal_or_noise import french, signals, verify

PPY = 12.0
# The Moskowitz-Ooi-Pedersen spec, in months: 12-month lookback, one-month
# hold. vol_window is 36 because `signals.realised_vol` needs min_periods=20
# and a 36-month window is the shortest round number that clears it with room.
SPECS = {
    "tsmom(12m, vol-scaled)":
        lambda c: signals.tsmom(c, lookback=12, vol_window=36, scale="vol"),
    "tsmom(12m, sign-only)":
        lambda c: signals.tsmom(c, lookback=12, vol_window=36, scale="sign"),
    "xsmom(12m, top/bottom 30%)":
        lambda c: signals.xsmom(c, lookback=12, quantile=0.3, skip=1),
}


def prices_from_returns(rets: pd.DataFrame) -> pd.DataFrame:
    """A total-return index, cumulated exactly from monthly returns."""
    return (1.0 + rets).cumprod()


def held_returns(signal: pd.DataFrame, rets: pd.DataFrame,
                 max_gross: float = 1.0) -> pd.Series:
    """Portfolio returns under this project's own lag-and-cap convention.

    One lag (`held = target.shift(1)`), gross capped BEFORE the lag, exactly as
    `portfolio.backtest` does it -- re-implemented here only because that
    function assumes daily bars and charges a per-bar funding rate that does
    not apply to a monthly equity index. No costs are charged: French's series
    has none either, so this stays comparable to UMD.
    """
    s = signal.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    gross = s.abs().sum(axis=1)
    scale = (max_gross / gross).clip(upper=1.0)
    scale = scale.replace([np.inf, -np.inf], 1.0).fillna(1.0)
    target = s.mul(scale, axis=0)
    held = target.shift(1)
    return (held * rets).sum(axis=1).dropna()


def describe(x: pd.Series, label: str, n_trials: int) -> dict:
    """Score one stretch with the project's OWN full stack, not a shortcut.

    The first version of this function compared the RAW annualised Sharpe to
    `minimum_detectable_sharpe` and printed PASS. That is a weaker test than
    the product this repository sells, and on this very series it gives the
    wrong answer: industry-portfolio momentum carries a lag-1 autocorrelation
    of +0.14, which inflates a naively annualised Sharpe by 14%. Using
    `verify.assess` applies the de-smoothing, the selection benchmark and the
    deflated-Sharpe threshold -- i.e. holds this code to the same bar the POC
    holds a stranger's track record to. It should never have been optional.
    """
    x = x.dropna()
    n, yrs = len(x), len(x) / PPY
    raw = float(x.mean() / x.std() * np.sqrt(PPY)) if x.std() > 0 else float('nan')
    rec = verify.TrackRecord(name=label, years=yrs, sharpe=raw,
                             n_trials=n_trials, periods_per_year=PPY,
                             autocorr=float(x.autocorr(1)))
    a = verify.assess(rec)
    return {'period': label, 'months': n, 'raw': round(raw, 3),
            'ac': round(float(x.autocorr(1)), 3),
            'desmoothed': round(a.sharpe_corrected, 3),
            'floor': round(a.mde, 3), 'need_y': round(a.years_needed, 1),
            'have_y': round(yrs, 1), 'verdict': a.verdict}


def summary(refresh: bool = False) -> dict:
    """The pre-1993 result, for anything that needs the number rather than the
    table: `build_decay_carousel.py` quotes it on a slide.

    Only the pre-publication span is returned, because that is the comparison
    that matters -- it is the one that lands 0.04 of Sharpe from Ken French's
    own UMD over the same era, which is what rules out "the implementation is
    simply wrong" as an explanation for every negative result in this file.
    The honest trial count is three: three specs were declared and three ran.
    """
    rets = french.industries(refresh=refresh)
    px = prices_from_returns(rets)
    k = len(SPECS)
    out = {"months": int(rets.shape[0]), "industries": int(rets.shape[1]),
           "first": rets.index[0].strftime("%Y"),
           "last": rets.index[-1].strftime("%Y"),
           "n_specs": k, "specs": {}}
    for name, make in SPECS.items():
        r = held_returns(make(px), rets)
        out["specs"][name] = describe(r.loc[:"1992-12-31"], "to 1992", k)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()

    rets = french.industries(refresh=a.refresh)
    px = prices_from_returns(rets)
    print(f"Ken French 48 industry portfolios: {rets.shape[0]:,} months, "
          f"{rets.shape[1]} industries, {rets.index[0].date()} -> "
          f"{rets.index[-1].date()}")
    print(f"detection floor prices in {len(SPECS)} specs tried, stated up front "
          f"so the count is not chosen afterwards.\n")

    out = {}
    for name, make in SPECS.items():
        r = held_returns(make(px), rets)
        out[name] = r
        k = len(SPECS)
        rows = [describe(r, 'full sample', k),
                describe(r.loc[:'1992-12-31'], 'to 1992 (pre-J&T)', k),
                describe(r.loc['1993-01-01':], '1993- (post-J&T)', k),
                describe(r.loc['2000-01-01':], '2000-', k)]
        print(f"{name}\n" + pd.DataFrame(rows).set_index("period").to_string()
              + "\n")

    print("by decade, annualised Sharpe")
    dec = pd.DataFrame({
        k: v.groupby((v.index.year // 10) * 10).apply(
            lambda x: float(x.mean() / x.std() * np.sqrt(PPY))
            if len(x) >= 60 and x.std() > 0 else np.nan)
        for k, v in out.items()})
    print(dec.round(2).to_string())

    # Both counts are reported because the answer differs between them, and
    # picking the kinder one afterwards is the move this repository is about
    # not making. Three is the honest count: three specs were run.
    print(f"\n{'=' * 74}\nVerdict on the implementation\n{'=' * 74}")
    for name, r in out.items():
        pre = r.loc[:'1992-12-31']
        for k in (1, len(SPECS)):
            d = describe(pre, name, k)
            print(f"  {name:<28s} charged for {k} spec{'s' if k > 1 else ' '}: "
                  f"raw {d['raw']:+.3f} -> de-smoothed {d['desmoothed']:+.3f} "
                  f"vs floor {d['floor']:.3f}  {d['verdict']}")
    print()
    print('  UMD over the same era scores +0.533 (Ken French, individual stocks).')
    print('  This repo scores +0.494 raw on industry portfolios -- two different')
    print('  implementations on two different portfolio sets, 0.04 of Sharpe apart.')
    print('  So the signals are computing momentum. Whether that clears the bar')
    print('  depends on the trial count, and at the honest count of three it')
    print('  misses by 0.015 of Sharpe. Reported as marginal, not as a pass.')

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
