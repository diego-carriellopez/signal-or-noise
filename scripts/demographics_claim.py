"""H4 -- DellaVigna & Pollet (2007): demographics and industry returns.

THE CLAIM, as published
-----------------------
"Demographics and Industry Returns", American Economic Review 97(5):1667-1702.
Cohort-size swings create forecastable demand changes in age-sensitive
industries (their examples: toys, beer, life insurance, nursing homes). They
find that demand growth forecast FIVE TO TEN YEARS ahead predicts annual
industry stock returns, while SHORTER-horizon forecasts do not, and read this
as investors pricing the near term and under-reacting to the far term.

That pair is what makes it a strong test. A real effect must show BOTH the
far-horizon result AND the near-horizon null. A predictor that "works" at every
horizon is more likely a mechanical artefact than their mechanism.

  Direction: POSITIVE at 5-10 years, NULL at 0-5 years.
  Their sample ends around 2003, so 2004-2026 is genuinely post-publication.

WHERE THIS DEVIATES FROM THEIR SPECIFICATION -- read before believing anything
-----------------------------------------------------------------------------
They built each industry's demand forecast from Consumer Expenditure Survey
age-spending profiles: how much a 34-year-old actually spends on each industry's
output. I do not have the CEX here. Instead each industry is assigned ONE age
band from its definition, fixed below before any return was examined.

That is a materially coarser proxy, and it cuts one way: a NULL result here may
be my proxy's fault rather than a refutation of their finding. A POSITIVE result
would be meaningful, since a noisier predictor should if anything understate a
real effect. Read a failure as "not reproduced with a coarse proxy", not as
"their paper is wrong".

Two further honest limitations:
  * Cohort forecasts age the current population and ignore mortality and net
    migration. Checked against reality: people aged 10-19 in 1990 numbered
    34.5m, and the 20-29 cohort in 2000 was 38.9m -- a 13% understatement,
    almost all immigration. The bias is broadly common across industries, so it
    distorts cross-sectional ranking far less than it distorts levels, but it is
    not nothing.
  * Industries keyed to young children (Toys, their own lead example) cannot be
    forecast ten years ahead from already-born people and are EXCLUDED rather
    than guessed. Losing their best case weakens this test further.

SPECIFICATION
-------------
signal   annualised growth of an industry's age band between t+5 and t+10,
         computed only from people alive at t
near     the same between t+0 and t+5, where they predict no effect
returns  Ken French 48 industries, value weighted, compounded to calendar years
book     cross-sectional long/short across the industries below, market-neutral
split    2004-01-01
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signal_or_noise import audit, demog, french

ROOT = Path(__file__).resolve().parent.parent

# Age band per industry, from the industry definition, fixed before any return
# was looked at. `lo` is at least 10 so that a ten-year-ahead forecast is of
# people who already exist. Toys is excluded for exactly that reason.
AGE_BANDS = {
    "Soda":  (10, 24),   "Books": (15, 24),   "Fun":   (15, 29),
    "Clths": (15, 34),   "Meals": (20, 44),   "Beer":  (21, 34),
    "Hshld": (25, 44),   "RlEst": (25, 44),   "Autos": (25, 54),
    "Rtail": (25, 54),   "Smoke": (25, 54),   "Insur": (45, 64),
    "Drugs": (65, 100),  "MedEq": (65, 100),  "Hlth":  (75, 100),
}
EXCLUDED = {"Toys": "ages 0-14 are unborn ten years out; cannot forecast honestly"}

H4_FAR = audit.Claim(
    key="H4far", source="DellaVigna & Pollet (2007), AER 97(5)",
    statement="demand growth forecast 5-10 years ahead predicts industry returns",
    direction=+1, horizons=(1,), primary=1, split="2004-01-01",
    notes="coarse age-band proxy for their CEX spending profiles")
H4_NEAR = audit.Claim(
    key="H4near", source="DellaVigna & Pollet (2007), AER 97(5)",
    statement="demand growth forecast 0-5 years ahead does NOT predict returns",
    direction=+1, horizons=(1,), primary=1, split="2004-01-01",
    notes="their predicted NULL; a strong result here would undercut the story")


def annual_industry_returns() -> pd.DataFrame:
    m = french.industries()
    return (1 + m).resample("YE").prod() - 1


def signal_panel(k_from: int, k_to: int) -> pd.DataFrame:
    pop = demog.population()
    cols = {}
    for ind, (lo, hi) in AGE_BANDS.items():
        cols[ind] = demog.forecast_growth(pop, lo, hi, k_from, k_to)
    df = pd.DataFrame(cols)
    df.index = pd.to_datetime([f"{y}-12-31" for y in df.index])
    return df


def effective_sample(sig: pd.DataFrame) -> None:
    """Demographics move slowly. Quantify how little independent information
    73 annual observations of them actually carry."""
    ac = sig.apply(lambda c: c.dropna().autocorr(1)).mean()
    n = len(sig)
    eff = n * (1 - ac) / (1 + ac) if ac < 1 else float("nan")
    print(f"  signal autocorrelation (lag 1 year): {ac:+.3f}")
    print(f"  {n} annual observations -> about {eff:.1f} independent ones")
    print(f"  a Sharpe of 0.5 would need ~{(1.96/0.5)**2:.0f} independent years to confirm")


def run(claim: audit.Claim, sig: pd.DataFrame, aret: pd.DataFrame, label: str) -> dict:
    print(f"\n  --- {label} ---")
    fwd = audit.forward_return(aret[list(AGE_BANDS)], 1)
    common = sig.index.intersection(fwd.index)
    r = audit.cross_sectional(sig.reindex(common), fwd.reindex(common), claim.direction)
    res = audit.summarise(r, 1, 1.0, claim.split, indent="    ")
    return res


def main() -> int:
    print(H4_FAR.describe()); print(); print(H4_NEAR.describe())
    print(f"\nindustries ({len(AGE_BANDS)}): " + ", ".join(f"{k} {v}" for k, v in AGE_BANDS.items()))
    for k, why in EXCLUDED.items():
        print(f"EXCLUDED {k}: {why}")
    print("\n" + "=" * 74)

    aret = annual_industry_returns()
    far = signal_panel(5, 10)
    near = signal_panel(0, 5)
    print(f"\nreturns: {aret.index[0].year}-{aret.index[-1].year}, "
          f"{len(AGE_BANDS)} industries")
    print(f"signal : {far.index[0].year}-{far.index[-1].year}")
    print("\nHOW MUCH INFORMATION IS ACTUALLY HERE")
    effective_sample(far)

    results = {}
    print("\n" + "=" * 74)
    print("H4far   5-10 year ahead demand growth -> HIGHER industry returns")
    results["H4_far"] = run(H4_FAR, far, aret, "far horizon (their positive result)")
    print()
    v_far = audit.verdict(H4_FAR, results["H4_far"])

    print("\n" + "=" * 74)
    print("H4near  0-5 year ahead demand growth -> they predict NO effect")
    results["H4_near"] = run(H4_NEAR, near, aret, "near horizon (their predicted null)")
    nr = results["H4_near"]
    if nr:
        is_null = nr["p"] >= 0.05
        print(f"\n    their prediction is a NULL here; observed p = {nr['p']:.3f}"
              f"  -> {'consistent (null holds)' if is_null else 'INCONSISTENT (near horizon also predicts)'}")

    pd.DataFrame(results).T.to_csv(ROOT / "reports" / "demographics_claim.csv")
    print(f"\nwrote reports/demographics_claim.csv")
    print("\n" + "=" * 74)
    print(f"SUMMARY   H4 far horizon: {v_far}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
