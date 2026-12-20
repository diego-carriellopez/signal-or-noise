"""H3 -- Charles Gave: the economy as energy transformed. PRE-REGISTERED.

THE CLAIM, as published
-----------------------
Gave's framework (Gavekal; "The General Theory of Portfolio Construction")
treats the economy as energy transformed: cheap, plentiful energy makes booms
and scarce, expensive energy makes busts. Two testable consequences, both
stated by him in print:

  H3a  Rising real energy costs precede weaker equity markets.
       Direction NEGATIVE on the broad market.
  H3b  In an energy shock, hold producers of energy rather than consumers of
       it. Direction POSITIVE on a producers-minus-consumers book.

THE DISTINCTION THAT DECIDES WHETHER THIS IS AN EDGE
----------------------------------------------------
"Energy producers do well when energy prices rise" is true and worthless: it is
a contemporaneous accounting identity, not a forecast. Oil companies earn more
when oil costs more, and their shares reprice the same month. You cannot trade
it unless you knew beforehand.

So H3b is tested PREDICTIVELY -- a signal built only from data published before
the holding period. The contemporaneous relation is also computed and printed,
labelled as NOT TRADEABLE, purely to show the size of the gap between the two.
If the predictive version is flat while the contemporaneous version is huge,
the framework describes the world correctly and still offers no edge.

SPECIFICATION -- one per claim, fixed before any result
------------------------------------------------------
signal     12-month log change in the REAL oil price (WTISPLC / CPIAUCSL),
           both moved to their measured publication dates by macro.as_known
horizon    12 months (primary), 6 and 24 reported as pre-declared secondaries
producers  Oil, Coal, Mines, Gold          (Ken French 48 industries)
consumers  Autos, Trans, Rtail, Txtls, Chems, Steel, BldMt, Whlsl, Meals,
           Hshld, Clths
           -- both lists assigned from industry definitions, before any return
              was examined
split      1980-01-01. Any energy framework written after the 1973 and 1979
           shocks was built knowing what they did; the post-1980 era is the
           part no energy theorist could have fitted. A 2005 split, by when
           Gave's own framework was circulating, is reported too.

DECISION RULE: the harness's standard four (signal_or_noise/audit.py).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signal_or_noise import audit, french, macro

ROOT = Path(__file__).resolve().parent.parent
MONTHS = 12.0

H3A = audit.Claim(
    key="H3a", source="Charles Gave / Gavekal, Four Quadrants framework",
    statement="rising real energy cost precedes weaker equity markets",
    direction=-1, horizons=(6, 12, 24), primary=12, split="1980-01-01",
    notes="tested on the US market factor (Mkt-RF), Ken French")
H3B = audit.Claim(
    key="H3b", source="Charles Gave / Gavekal, Four Quadrants framework",
    statement="in an energy shock, energy producers beat energy consumers",
    direction=+1, horizons=(6, 12, 24), primary=12, split="1980-01-01",
    notes="PREDICTIVE only; the contemporaneous version is an identity")


def real_oil_signal() -> pd.Series:
    """12-month log change in the real oil price, as known at each month end."""
    oil = macro.as_known(macro.fetch("WTISPLC"), series="WTISPLC")
    cpi = macro.as_known(macro.fetch("CPIAUCSL"), series="CPIAUCSL")
    oil = oil.resample("ME").last()
    cpi = cpi.resample("ME").last()
    real = (oil / cpi).dropna()
    return np.log(real).diff(12).dropna().rename("real_oil_12m")


def main() -> int:
    print(H3A.describe()); print(); print(H3B.describe())
    print("\n" + "=" * 74)

    sig = real_oil_signal()
    ind = french.industries()
    ff = french.factors()
    mkt = ff["Mkt-RF"]

    prod = [c for c in french.PRODUCERS if c in ind.columns]
    cons = [c for c in french.CONSUMERS if c in ind.columns]
    # Equal-weight baskets. Require a real price for every leg of the month.
    pmc = ind[prod].mean(axis=1) - ind[cons].mean(axis=1)
    pmc = pmc.dropna().rename("producers_minus_consumers")

    print(f"\nsignal : {sig.index[0].date()} -> {sig.index[-1].date()} "
          f"({len(sig)} months), real oil 12m log change")
    print(f"market : Mkt-RF {mkt.index[0].date()} -> {mkt.index[-1].date()}")
    print(f"P-minus-C: {len(prod)} producers {prod}")
    print(f"           {len(cons)} consumers {cons}")
    print(f"           {pmc.index[0].date()} -> {pmc.index[-1].date()}")

    results = {}

    print("\n" + "=" * 74)
    print("H3a  rising real energy cost -> WEAKER broad equity market")
    for h in H3A.horizons:
        print(f"\n  --- horizon {h} months"
              f"{'  (PRIMARY, pre-registered)' if h == H3A.primary else ''} ---")
        r = audit.timing(sig, audit.forward_return(mkt, h), H3A.direction)
        results[f"H3a_{h}m"] = audit.summarise(r, h, MONTHS, H3A.split, indent="    ")
    print()
    v_a = audit.verdict(H3A, results[f"H3a_{H3A.primary}m"])

    print("\n" + "=" * 74)
    print("H3b  rising real energy cost -> PRODUCERS beat CONSUMERS")
    print("\n  >>> NOT TRADEABLE, shown for contrast: the same-month relation")
    same = audit.timing(sig, pmc.reindex(sig.index), H3B.direction)
    m, t, n = audit.newey_west_t(same.dropna())
    print(f"      contemporaneous   {m*MONTHS*100:+6.2f}%/yr  t_NW {t:+5.2f}  n={n}")
    print(f"      correlation(signal, same-month P-minus-C) = "
          f"{sig.corr(pmc.reindex(sig.index)):+.3f}")
    print("      ^ an accounting identity: oil firms earn more when oil costs")
    print("        more, and reprice that month. No forecast, so no edge.")

    for h in H3B.horizons:
        print(f"\n  --- PREDICTIVE, horizon {h} months"
              f"{'  (PRIMARY, pre-registered)' if h == H3B.primary else ''} ---")
        r = audit.timing(sig, audit.forward_return(pmc, h), H3B.direction)
        results[f"H3b_{h}m"] = audit.summarise(r, h, MONTHS, H3B.split, indent="    ")
    print()
    v_b = audit.verdict(H3B, results[f"H3b_{H3B.primary}m"])

    # Pre-declared alternative split: Gave's own framework in circulation.
    print("\n" + "=" * 74)
    print("alternative split 2005-01-01 (Gave's framework in circulation)")
    for key, claim, series in (("H3a", H3A, mkt), ("H3b", H3B, pmc)):
        r = audit.timing(sig, audit.forward_return(series, claim.primary), claim.direction)
        print(f"\n  {key} at {claim.primary}m, split 2005:")
        audit.summarise(r, claim.primary, MONTHS, "2005-01-01", indent="    ")

    pd.DataFrame(results).T.to_csv(ROOT / "reports" / "energy_claim.csv")
    print(f"\nwrote reports/energy_claim.csv")
    print("\n" + "=" * 74)
    print(f"SUMMARY   H3a market timing: {v_a}    H3b producers vs consumers: {v_b}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
