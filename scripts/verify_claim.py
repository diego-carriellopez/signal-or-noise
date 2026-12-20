#!/usr/bin/env python3
"""Can this track record be known to work? -- the POC.

Takes what a manager can put in an email and returns a number and a decision.
Not "is this strategy good" -- that question usually has no answer, which is
what the rest of this repo cost us to establish. This asks whether the
evidence offered could settle the question AT ALL.

    python scripts/verify_claim.py --name "Fund X" --years 3 --sharpe 1.2 \
        --trials 50 --freq monthly

    python scripts/verify_claim.py --demo       # the panel, including our own

Every input makes the answer better for the manager when given honestly. The
one that does the damage is `--trials`, and a manager who will not say how
many variants were tried has answered the question a different way.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from signal_or_noise.verify import REFERENCE, TrackRecord, assess

FREQ = {"daily": 252.0, "weekly": 52.0, "monthly": 12.0, "quarterly": 4.0}

W = 78
MARK = {"ESTABLISHED": "PASS", "NOT ESTABLISHED": "INSUFFICIENT",
        "IMPLAUSIBLE": "IMPLAUSIBLE", "INSUFFICIENT DATA": "NO DATA"}


def report(a) -> str:
    r = a.record
    L = ["=" * W,
         f"  {r.name}",
         "=" * W, "",
         f"  VERDICT: {a.verdict}", ""]
    for why in a.reasons:
        for i, line in enumerate(_wrap(why, W - 8)):
            L.append(f"    {'- ' if i == 0 else '  '}{line}")
    L += ["", "  " + "-" * (W - 4), ""]

    sr = a.sharpe_corrected
    rows = [
        ("claimed annual Sharpe", f"{r.sharpe:.2f}"),
    ]
    if abs(sr - r.sharpe) > 5e-3:
        rows.append(("after de-smoothing", f"{sr:.2f}"
                     f"   (lag-1 rho {r.autocorr:+.2f})"))
    rows += [
        ("history supplied", f"{r.years:.1f} years"
                             f"  ({r.n_obs:,.0f} observations)"),
        ("variants tried", f"{r.n_trials:,}"),
        ("", ""),
        ("selection benchmark",
         f"{a.benchmark:.2f}   best of {r.n_trials:,} null tries"),
        ("detection floor (80% power)",
         f"{a.mde:.2f}   two-sided; {a.mde_one_sided:.2f} one-sided"),
        ("deflated Sharpe",
         f"{a.dsr.get('dsr', float('nan')):.3f}"
         + ("   (normal moments assumed)" if a.dsr.get("assumed_normal") else "")),
        ("multiple-testing haircut",
         f"{a.haircut['haircut']:.0%}   {sr:.2f} -> {a.haircut['sharpe_adj']:.2f}"),
        ("", ""),
        ("years needed at this size",
         "never" if not np.isfinite(a.years_needed) else f"{a.years_needed:.1f}"),
        ("years still missing",
         "n/a" if not np.isfinite(a.years_short)
         else ("none" if a.years_short <= 0 else f"{a.years_short:.1f}")),
    ]
    for k, v in rows:
        L.append(f"  {k:<30s} {v}" if k else "")
    L += ["", "=" * W]
    return "\n".join(L)


def _wrap(s: str, n: int) -> list[str]:
    out, line = [], ""
    for w in s.split():
        if len(line) + len(w) + 1 > n:
            out.append(line); line = w
        else:
            line = f"{line} {w}".strip()
    if line:
        out.append(line)
    return out or [""]


# Illustrative archetypes, NOT real funds -- the shapes an allocator actually
# sees. The only real track records here are our own, and they are marked.
DEMO = [
    TrackRecord("The three-year wonder  [illustrative]", 3.0, 1.2, 50),
    TrackRecord("The quiet credit fund  [illustrative]", 7.0, 1.8, 10,
                autocorr=0.45, skew=-1.2, kurtosis=8.0,
                note="smooth marks, left tail"),
    TrackRecord("The quant shop's best book  [illustrative]", 5.0, 2.1, 5000,
                note="an honest shop that admits the search"),
    TrackRecord("The long boring one  [illustrative]", 22.0, 0.9, 2),
    TrackRecord("60/40 SPY/IEF  [MEASURED, this repo]", 20.8, 0.75, 1),
    TrackRecord("Crypto perps agent  [MEASURED, this repo]", 2.9, 0.48, 32),
    TrackRecord("ATOM market making  [OUR ERROR, FINDINGS 14/15]",
                0.09, 184.0, 9, periods_per_year=252.0),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="Unnamed track record")
    ap.add_argument("--years", type=float)
    ap.add_argument("--sharpe", type=float)
    ap.add_argument("--trials", type=int, default=1,
                    help="variants tried before this one was shown to you")
    ap.add_argument("--freq", choices=sorted(FREQ), default="monthly")
    ap.add_argument("--autocorr", type=float, default=0.0,
                    help="lag-1 autocorrelation of the reported returns")
    ap.add_argument("--skew", type=float, default=0.0)
    ap.add_argument("--kurtosis", type=float, default=3.0,
                    help="NON-excess: 3.0 is normal")
    ap.add_argument("--power", type=float, default=0.80)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    if a.demo:
        out = [assess(r, power=a.power, alpha=a.alpha) for r in DEMO]
        if a.json:
            print(json.dumps([x.as_dict() for x in out], indent=2, default=str))
            return 0
        print(__doc__.strip().split("\n")[0])
        print()
        print(f"  {'track record':<48s} {'claim':>6s} {'floor':>6s} "
              f"{'need':>7s} {'have':>6s} {'verdict':>13s}")
        print("  claim and floor are annual Sharpe; floor is 80% power, "
              "two-sided, after")
        print("  pricing in the variants tried. 'need' is years to reach that "
              "floor.")
        print("  " + "-" * (W + 10))
        for x in out:
            need = ("never" if not np.isfinite(x.years_needed)
                    else f"<0.1y" if x.years_needed < 0.1
                    else f"{x.years_needed:.1f}y")
            nm = x.record.name if len(x.record.name) <= 48 else x.record.name[:45] + "..."
            print(f"  {nm:<48s} {x.record.sharpe:>6.2f} "
                  f"{x.mde:>6.2f} {need:>7s} {x.record.years:>5.1f}y "
                  f"{MARK[x.verdict]:>13s}")
        print()
        for x in out:
            print(report(x)); print()
        print("  Reference annual Sharpes, for scale:")
        for k, v in sorted(REFERENCE.items(), key=lambda kv: kv[1]):
            print(f"    {v:>6.2f}   {k}")
        return 0

    if a.years is None or a.sharpe is None:
        ap.error("--years and --sharpe are required (or use --demo)")

    rec = TrackRecord(a.name, a.years, a.sharpe, a.trials, FREQ[a.freq],
                      a.skew, a.kurtosis, a.autocorr)
    res = assess(rec, power=a.power, alpha=a.alpha)
    print(json.dumps(res.as_dict(), indent=2, default=str) if a.json
          else report(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
