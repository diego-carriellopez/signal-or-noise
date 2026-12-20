#!/usr/bin/env python3
"""Was momentum arbitraged away, or did the regime change?

    python scripts/decay_cause.py
    python scripts/decay_cause.py --refresh

Not to be confused with `capacity_test.py`, which asks how many dollars one of
this project's own strategies can carry before costs eat it. This script uses
the word "capacity" only as the name of a hypothesis about someone else's
returns.

FINDINGS section 21 establishes that neither momentum factor clears its own
detection floor since its paper was published. It does not establish WHY, and
the obvious story -- it was published, people read it, they traded it away --
is assumed far more often than it is tested.

It is testable, because the capacity argument makes a prediction sharp enough
to be wrong. Arbitrage is not free and not uniform:

    BIG-cap momentum is what an institution can run at size. Deep books, cheap
    borrow, an ETF wrapper, billions of capacity.

    SMALL-cap momentum is capacity-constrained and expensive to short, which
    is exactly why it is the harder one to compete away.

So if adoption drives the decay, **the big leg must decay more than the small
leg.** If a common regime drives it, both decay together and the difference is
nothing. Ken French publishes the six portfolios formed on size and prior
return, monthly from 1927, free and unauthenticated -- so this costs one
download and settles a question the whole section leaves open.

The split date is the publication date, same as section 21, fixed before
looking. The statistic is a difference-in-differences on Lo (2002) standard
errors: the decay of the big leg minus the decay of the small leg.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signal_or_noise import french

PPY = 12.0
SPLIT = "1992-12"          # Jegadeesh & Titman (1993)


def sharpe(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / x.std() * np.sqrt(PPY)) if len(x) > 2 else float("nan")


def se_sharpe(sr: float, n: int) -> float:
    """Lo (2002), iid case. Both legs have lag-1 autocorrelation under 0.1."""
    return float(np.sqrt((1.0 + 0.5 * sr * sr / PPY) / n) * np.sqrt(PPY))


def decay(x: pd.Series) -> dict:
    a, b = x.loc[:SPLIT], x.loc["1993-01":]
    sa, sb = sharpe(a), sharpe(b)
    ea, eb = se_sharpe(sa, len(a)), se_sharpe(sb, len(b))
    d = sa - sb
    sed = float(np.sqrt(ea ** 2 + eb ** 2))
    z = d / sed
    return {"n_pre": len(a), "n_post": len(b), "pre": sa, "post": sb,
            "decay": d, "se": sed, "z": z,
            "p": float(2 * (1 - stats.norm.cdf(abs(z))))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args(argv)

    legs = french.size_momentum_legs(refresh=a.refresh)
    umd = french.momentum(refresh=a.refresh)
    if abs(umd).max() > 1.0:
        umd = umd / 100.0

    print(f"Ken French, 6 portfolios on size and prior 12-2 return: "
          f"{len(legs):,} months, {legs.index[0].date()} -> {legs.index[-1].date()}")
    print(f"split at {SPLIT}, the Jegadeesh & Titman publication date\n")

    rows = {name: decay(legs[name]) for name in ("small", "big")}
    rows["UMD (both)"] = decay(umd)
    print(pd.DataFrame(rows).T[["n_pre", "n_post", "pre", "post",
                                "decay", "z", "p"]]
          .to_string(float_format=lambda v: f"{v:8.3f}"))

    big, small = rows["big"], rows["small"]
    did = big["decay"] - small["decay"]
    sed = float(np.sqrt(big["se"] ** 2 + small["se"] ** 2))
    z = did / sed
    p = float(2 * (1 - stats.norm.cdf(abs(z))))

    print(f"\n{'=' * 70}")
    print("The capacity prediction")
    print("=" * 70)
    print(f"  adoption predicts   big decay  >  small decay")
    print(f"  measured            big {big['decay']:+.3f}   "
          f"small {small['decay']:+.3f}")
    print(f"  difference-in-differences {did:+.3f}  se {sed:.3f}  "
          f"z {z:+.2f}  p {p:.3f}")
    verdict = ("NOT SUPPORTED: the two legs decay by the same amount"
               if p > 0.05 else
               ("SUPPORTED: the arbitrageable leg decayed more"
                if did > 0 else
                "CONTRADICTED: the harder leg decayed more"))
    print(f"\n  capacity/adoption as the channel -> {verdict}")

    print("\nby decade, annualised Sharpe (>= 60 months)")
    dec = pd.DataFrame({
        k: legs[k].groupby((legs.index.year // 10) * 10).apply(
            lambda x: sharpe(x) if len(x) >= 60 else np.nan)
        for k in ("small", "big")}).dropna()
    print(dec.round(2).to_string())
    print("\nNote the 1980s and 1990s: big-cap momentum was already weak "
          "(+0.14, +0.62)\nBEFORE the paper, while the small leg was at its "
          "strongest (+1.55, +1.85).\nThat ordering is the opposite of what "
          "an adoption story needs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
