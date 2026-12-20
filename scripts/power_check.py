"""What could these tests have detected, if it had been there?

Sections 4, 5, 8, 11 and 12 all returned FAIL or STOP, and section 10 reads
those as "no tradeable edge has been demonstrated." That sentence is correct
and is routinely misread -- including by the person who wrote it -- as "no
tradeable edge exists."

The difference is statistical power. Every tool in this project controls the
FALSE POSITIVE rate: pre-registration stops the hypothesis moving, Deflated
Sharpe prices the number of trials, Hansen SPA prices the search, BH-FDR
prices the family. Not one of them says anything about the FALSE NEGATIVE
rate, and a test too weak to see an effect reports its absence exactly as
confidently as a test that looked properly and found nothing.

So this asks the complementary question the rest of the project never does:
given the sample lengths actually used, how large would an edge have had to be
for us to see it?

Nothing here is a backtest and nothing here can be fitted. It is the power
function of a t-test on the samples we committed to.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ALPHA = 0.05
N_TESTS = 32          # the whole family in FINDINGS sections 4, 5, 8, 11
ETF_YEARS = 20.8      # 2006-02 to 2026-12
CRYPTO_YEARS = 2.9    # the paper account's replay window


def power(sharpe: float, years: float, alpha: float = ALPHA,
          n_tests: int = 1) -> float:
    """P(reject the null | a true annual Sharpe of `sharpe`), one-sided.

    The annualised Sharpe estimator has standard error ~1/sqrt(years), so
    t ~ Normal(sharpe * sqrt(years), 1). With `n_tests` under Benjamini-Hochberg
    and nothing else significant -- our situation exactly -- the bar a lone true
    effect must clear is alpha/n_tests, the Bonferroni case.
    """
    # TWO-SIDED, to match sections 6 and 11, which use 1.96. An earlier version
    # of this script was one-sided (1.645) while the prose it fed was two-sided;
    # that is a ~30% swing on every years-to-confirm figure. See section 15.
    crit = stats.norm.ppf(1 - alpha / (2 * n_tests))
    return float(1 - stats.norm.cdf(crit - sharpe * np.sqrt(years)))


def detectable(years: float, target: float = 0.5, alpha: float = ALPHA,
               n_tests: int = 1) -> float:
    """The Sharpe at which power reaches `target`."""
    crit = stats.norm.ppf(1 - alpha / (2 * n_tests))
    return float((crit + stats.norm.ppf(target)) / np.sqrt(years))


def main() -> int:
    print(__doc__.strip())
    print("\n" + "=" * 74 + "\n")

    print("Power to detect a true edge, by its size and our sample\n")
    print(f"{'true Sharpe':>12s} {'ETF 20.8yr':>12s} {'crypto 2.9yr':>14s} "
          f"{'ETF, 32 tests':>15s}")
    print("-" * 56)
    for s in (0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5):
        print(f"{s:>12.1f} {power(s, ETF_YEARS)*100:>11.1f}% "
              f"{power(s, CRYPTO_YEARS)*100:>13.1f}% "
              f"{power(s, ETF_YEARS, n_tests=N_TESTS)*100:>14.1f}%")

    print("\nSmallest Sharpe we had an even chance of seeing (50% power)\n")
    for yrs, nt, label in ((ETF_YEARS, 1, "ETF panel, one test"),
                           (ETF_YEARS, N_TESTS, "ETF panel, all 32 tests"),
                           (CRYPTO_YEARS, 1, "crypto agent, one test")):
        print(f"  {label:<28s} {detectable(yrs, 0.5, n_tests=nt):>5.2f}")

    print("\nAnd at 80% power, the usual standard for designing a study\n")
    for yrs, nt, label in ((ETF_YEARS, 1, "ETF panel, one test"),
                           (ETF_YEARS, N_TESTS, "ETF panel, all 32 tests"),
                           (CRYPTO_YEARS, 1, "crypto agent, one test")):
        print(f"  {label:<28s} {detectable(yrs, 0.8, n_tests=nt):>5.2f}")

    print("\n--- What 0 of 32 actually tells us ---\n")
    print("If EVERY hypothesis tested had been real, at a plausible size:\n")
    for s, lab in ((0.38, "a 60/40-sized edge"),
                   (0.25, "a published anomaly after McLean-Pontiff decay"),
                   (0.15, "a small persistent premium")):
        p = power(s, ETF_YEARS, n_tests=N_TESTS)
        exp = N_TESTS * p
        p_zero = (1 - p) ** N_TESTS
        print(f"  Sharpe {s:.2f}  {lab}")
        print(f"      detected {p*100:5.1f}% of the time -> {exp:4.1f} of 32 expected hits")
        print(f"      P(observing zero anyway) = {p_zero*100:.1f}%\n")

    print("Reference points for the sizes above:")
    print("  60/40 SPY/IEF over cash, measured here      0.75   (was 0.38)")
    print("  SPY buy & hold over cash, measured here     0.66   (was 0.40)")
    print("    the old pair used a constant 4.3% cash rate against a sample whose")
    print("    realized rate averaged 1.675%/yr. See FINDINGS section 15.")
    print("  McLean & Pontiff (2016): published anomalies decay ~58% post-publication\n")

    print("CONCLUSION")
    print("-" * 74)
    print("At 80% power the battery resolves a Sharpe of ~0.83; the 0.65 figure that")
    print("an earlier version of this script called \"reliably\" is the 50% point, a")
    print("coin flip. But the diversified holdings these were measured against run")
    print("0.45-0.75 against the realized cash rate, not 0.38-0.40, so the gap is")
    print("narrower than it looked: 60/40 and dual momentum clear t=3.4 on this")
    print("sample. The timing strategies failed where there WAS power to see them.")
    print("These results bound how much we could have been fooled. They do not bound")
    print("how much we missed, and nothing in this project measures that.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
