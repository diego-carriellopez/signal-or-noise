#!/usr/bin/env python3
"""Does momentum still exist? Ask the data that discovered it.

    python scripts/decay_test.py
    python scripts/decay_test.py --refresh     # re-download both sources

Every negative result in FINDINGS 15-20 rests on 2,178 days of one market, and
the obvious objection is that the window is too short, the market too strange,
or this project's implementation wrong. This script removes the objection by
leaving the project's code out of it entirely. It tests the PHENOMENON, using
the published factor returns of the researchers who found it:

  cross-sectional momentum  Fama-French UMD, monthly from 1927 -- the
                            winners-minus-losers portfolio of Jegadeesh &
                            Titman (1993). 99.8 years.
  time-series momentum      AQR's TSMOM factors, monthly from 1985 -- the
                            updated portfolios of Moskowitz, Ooi & Pedersen
                            (2012), across global equity index, FX, fixed
                            income and commodity futures. 41.4 years.

Both are paper portfolios: no transaction costs, no capacity limit, no borrow.
They are an UPPER BOUND on what the effect was worth, not an estimate of what
anyone earned. That matters for reading the result, because the result is
already weak before any cost is charged.

The split dates are the publication dates, fixed before looking at the series.
A single break point can be made to say almost anything, so the decade table is
printed too and nothing here depends on one cut.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signal_or_noise import aqr, french, verify

PPY = 12.0


def sharpe(x: pd.Series) -> float:
    x = x.dropna()
    if len(x) < 3 or x.std() == 0:
        return float("nan")
    return float(x.mean() / x.std() * np.sqrt(PPY))


def se_sharpe(sr: float, n: int) -> float:
    """Lo (2002) standard error of an annualised Sharpe, iid case.

    The autocorrelation of both series is under 0.03 at lag 1, so the iid
    correction is the right one here; `verify.autocorrelation_inflation` is
    what to reach for when it is not.
    """
    return float(np.sqrt((1.0 + 0.5 * sr ** 2 / PPY) / n) * np.sqrt(PPY))


def describe(x: pd.Series, label: str) -> dict:
    x = x.dropna()
    n, yrs = len(x), len(x) / PPY
    sr = sharpe(x)
    t = sr * np.sqrt(yrs)
    floor = verify.minimum_detectable_sharpe(yrs, 1, PPY)
    return {
        "period": label, "months": n, "years": round(yrs, 1),
        "sharpe": round(sr, 3), "t": round(t, 2),
        "p": round(float(2 * stats.norm.sf(abs(t))), 4),
        "floor": round(floor, 2),
        "clears": "yes" if sr >= floor else "NO",
        "ann_ret": round(float(x.mean() * PPY), 4),
        "worst12m": round(float(x.rolling(12).sum().min()), 3),
    }


def decay(a: pd.Series, b: pd.Series) -> dict:
    """Is the drop between two periods bigger than sampling noise?"""
    a, b = a.dropna(), b.dropna()
    sa, sb = sharpe(a), sharpe(b)
    d = sa - sb
    se = float(np.sqrt(se_sharpe(sa, len(a)) ** 2 + se_sharpe(sb, len(b)) ** 2))
    z = d / se if se > 0 else float("nan")
    return {"drop": round(d, 3), "se": round(se, 3), "z": round(z, 2),
            "p": round(float(2 * stats.norm.sf(abs(z))), 4)}


def decades(x: pd.Series) -> pd.DataFrame:
    x = x.dropna()
    g = x.groupby((x.index.year // 10) * 10)
    return pd.DataFrame({
        "months": g.size(),
        "sharpe": g.apply(sharpe).round(2),
        "ann_ret": (g.mean() * PPY).round(3),
    })


def report(x: pd.Series, name: str, published: str, paper: str) -> None:
    pre, post = x.loc[:published].iloc[:-1], x.loc[published:]
    print(f"\n{'=' * 78}\n{name}\n  {paper}\n{'=' * 78}")
    rows = [describe(x, "full sample"),
            describe(pre, f"to {pd.Timestamp(published).year - 1} (pre-publication)"),
            describe(post, f"{pd.Timestamp(published).year}- (post-publication)")]
    print(pd.DataFrame(rows).set_index("period").to_string())

    d = decay(pre, post)
    print(f"\n  decay: Sharpe fell {d['drop']:+.3f} (se {d['se']:.3f}), "
          f"z = {d['z']:+.2f}, p = {d['p']:.4f}")
    srp = sharpe(post)
    if np.isfinite(srp) and srp > 0:
        need = verify.years_to_confirm(srp, periods_per_year=PPY)
        print(f"  a {srp:+.2f} Sharpe needs {need:.0f} years to confirm at 80% "
              f"power; the post-publication sample has {len(post.dropna()) / PPY:.1f}")
    print(f"\n  by decade:\n{decades(x).to_string()}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true",
                    help="re-download both sources instead of using the cache")
    a = ap.parse_args()

    umd = french.momentum(refresh=a.refresh)
    ts = aqr.tsmom(refresh=a.refresh)

    report(umd, "CROSS-SECTIONAL MOMENTUM  (Fama-French UMD, US equities)",
           "1993-01-01",
           "Jegadeesh & Titman 1993, Journal of Finance 48(1), 65-91")
    report(ts["TSMOM"], "TIME-SERIES MOMENTUM  (AQR, 58 global futures markets)",
           aqr.PUBLISHED,
           "Moskowitz, Ooi & Pedersen 2012, J. Financial Economics 104(2), 228-250")

    print(f"\n{'=' * 78}\nTSMOM by asset class, split at publication\n{'=' * 78}")
    rows = []
    for c, what in aqr.CLASSES.items():
        if c not in ts.columns:
            continue
        pre = ts[c].loc[:aqr.PUBLISHED].iloc[:-1]
        post = ts[c].loc[aqr.PUBLISHED:]
        d = decay(pre, post)
        rows.append({"factor": c, "what": what,
                     "SR pre": round(sharpe(pre), 2),
                     "SR post": round(sharpe(post), 2),
                     "post t": round(sharpe(post) * np.sqrt(len(post.dropna()) / PPY), 2),
                     "z": d["z"], "p": d["p"]})
    print(pd.DataFrame(rows).set_index("factor").to_string())

    print(f"""
{'=' * 78}
What this does and does not say
{'=' * 78}
  It does NOT say momentum stopped working. Every period above is positive,
  and the two families do not say the same thing. TSMOM's post-publication
  drop is significant (z = +2.9, p = 0.004). UMD's is not (z = +1.2, p = 0.24)
  -- it is a weak recent stretch, and UMD has had one before: the whole of the
  1930s scored -0.01, and the 1950s then scored +1.36. A bad decade is not
  evidence an effect has gone. It is evidence that decades are short.

  What it does say is that this project's negative results are not a
  measurement failure. FINDINGS 16-20 could not distinguish momentum from luck
  on six years of one market, and neither post-publication sample here clears
  its own detection floor either -- UMD {sharpe(umd.loc['1993-01-01':]):.2f} against {verify.minimum_detectable_sharpe(len(umd.loc['1993-01-01':].dropna()) / PPY, 1, PPY):.2f} over 33.8 years,
  TSMOM {sharpe(ts['TSMOM'].loc[aqr.PUBLISHED:]):.2f} against {verify.minimum_detectable_sharpe(len(ts['TSMOM'].loc[aqr.PUBLISHED:].dropna()) / PPY, 1, PPY):.2f} over 14.4. Using the discoverers' own portfolios,
  before any transaction cost, on a century and on forty years.

  The split dates are the publication dates and not dates chosen from the
  series. That distinction is load-bearing: cut TSMOM at 2000 instead and it
  scores {sharpe(ts['TSMOM'].loc['2000-01-01':]):.2f} against a floor of {verify.minimum_detectable_sharpe(len(ts['TSMOM'].loc['2000-01-01':].dropna()) / PPY, 1, PPY):.2f} and DOES clear. Its 2000s were a good
  decade; the weakness is the 2010s. Moving the cut to 2010 to make the
  stronger claim work would be fitting the break point to the answer.

  Both series are paper portfolios: no costs, no capacity, no borrow. At
  TSMOM's {ts['TSMOM'].std() * np.sqrt(PPY):.1%} annual volatility, this project's 7bp round trip
  costs {0.0007 * 12 / (ts['TSMOM'].std() * np.sqrt(PPY)):.2f} of annual Sharpe per 100% of monthly turnover -- so
  {0.0007 * 12 / (ts['TSMOM'].std() * np.sqrt(PPY)):.2f} if the book turns over fully every month and less if it does
  not. The turnover of these portfolios is not published, so that is an
  arithmetic conversion and not a measurement of them. Either way the
  published numbers are a ceiling, and the recent ones are already at 0.38.
""")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
