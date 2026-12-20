"""Run every pre-registered claim and correct across the whole family.

This is the point of the harness. Testing six hypotheses and reporting the one
with p < 0.05 is not evidence -- at alpha 0.05 roughly one in twenty tests looks
significant with nothing behind it, and this registry runs more than twenty.
Every p-value produced anywhere goes through Benjamini-Hochberg as ONE family,
and the count of tests is printed whether or not they produced a result.

The claims, all published by other people before we looked:

  H1    Baron & Xiong (2017), QJE            credit expansion -> lower returns
  H2    Biggs-Mayer-Pick / Keen              credit impulse -> higher returns
  H3a   Charles Gave / Gavekal               energy cost -> weaker market
  H3b   Charles Gave / Gavekal               energy cost -> producers > consumers
  H4far DellaVigna & Pollet (2007), AER      5-10y demand growth -> returns
  H4near DellaVigna & Pollet (2007), AER     0-5y demand growth -> no effect

Each was declared with its direction, horizons and primary horizon fixed in
advance. Secondary horizons are reported and counted in the family, because
dropping them and correcting only over the primaries would understate the
search -- the whole error this file exists to prevent.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from signal_or_noise import audit, demog, french, macro, stats


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    print(__doc__.strip())
    print("\n" + "=" * 78)

    mc = _load("macro_claims")
    ec = _load("energy_claim")
    dc = _load("demographics_claim")

    rows = []

    def add(key, source, horizon, periods, split, r, direction):
        L = audit.lags_for(horizon)
        r = r.dropna()
        if len(r) < 20:
            rows.append({"claim": key, "horizon": horizon, "n": len(r),
                         "ann": np.nan, "t": np.nan, "p": np.nan,
                         "post_ann": np.nan, "note": "too few observations"})
            return
        m, t, n = audit.newey_west_t(r, lags=L)
        p = audit.block_bootstrap_p(r, block=L)
        post = r.loc[split:].dropna()
        pm = audit.newey_west_t(post, lags=L)[0] if len(post) > 10 else np.nan
        ann = lambda v: (1 + v) ** (periods / horizon) - 1
        rows.append({"claim": key, "horizon": horizon, "n": n,
                     "ann": ann(m), "t": t, "p": p,
                     "post_ann": ann(pm) if pd.notna(pm) else np.nan, "note": ""})

    # --- H1 / H2: credit, 8-country panel, quarterly -------------------------
    _, qret, creditq, _ = mc.build_panel()
    bx = macro.credit_growth(creditq, quarters=12)
    ci = macro.credit_impulse(creditq, quarters=4)
    for h in (4, 8, 12):
        add("H1 Baron-Xiong", "QJE 2017", h, 4.0, "2013-01-01",
            mc.cross_sectional(bx, mc.forward_return(qret, h), -1), -1)
    for h in (1, 4):
        add("H2 credit impulse", "BMP/Keen", h, 4.0, "2013-01-01",
            mc.cross_sectional(ci, mc.forward_return(qret, h), +1), +1)

    # --- H3: energy, US market and producers-minus-consumers, monthly --------
    sig = ec.real_oil_signal()
    ind = french.industries()
    mkt = french.factors()["Mkt-RF"]
    pmc = (ind[[c for c in french.PRODUCERS if c in ind]].mean(axis=1)
           - ind[[c for c in french.CONSUMERS if c in ind]].mean(axis=1)).dropna()
    for h in (6, 12, 24):
        add("H3a energy->market", "Gave", h, 12.0, "1980-01-01",
            audit.timing(sig, audit.forward_return(mkt, h), -1), -1)
    for h in (6, 12, 24):
        add("H3b prod>cons", "Gave", h, 12.0, "1980-01-01",
            audit.timing(sig, audit.forward_return(pmc, h), +1), +1)

    # --- H4: demographics, 15 industries, annual ----------------------------
    aret = dc.annual_industry_returns()
    for label, (kf, kt) in (("H4far demog 5-10y", (5, 10)), ("H4near demog 0-5y", (0, 5))):
        s = dc.signal_panel(kf, kt)
        fwd = audit.forward_return(aret[list(dc.AGE_BANDS)], 1)
        common = s.index.intersection(fwd.index)
        add(label, "AER 2007", 1, 1.0, "2004-01-01",
            audit.cross_sectional(s.reindex(common), fwd.reindex(common), +1), +1)

    df = pd.DataFrame(rows)
    rej, adj = stats.benjamini_hochberg(df["p"].to_numpy(), alpha=0.05)
    df["p_adj"] = adj
    df["significant"] = rej

    print(f"\nFAMILY: {len(df)} tests across {df['claim'].nunique()} claims "
          f"({df['p'].isna().sum()} produced no usable sample)\n")
    show = df.copy()
    for c in ("ann", "post_ann"):
        show[c] = (show[c] * 100).map(lambda v: f"{v:+6.2f}%" if pd.notna(v) else "    -")
    for c in ("t",):
        show[c] = show[c].map(lambda v: f"{v:+5.2f}" if pd.notna(v) else "    -")
    for c in ("p", "p_adj"):
        show[c] = show[c].map(lambda v: f"{v:.3f}" if pd.notna(v) else "    -")
    print(show[["claim", "horizon", "n", "ann", "t", "p", "p_adj",
                "post_ann", "significant"]].to_string(index=False))

    n_sig = int(df["significant"].sum())
    print(f"\nAfter Benjamini-Hochberg at alpha = 0.05 across all "
          f"{int(df['p'].notna().sum())} usable tests: "
          f"{n_sig} significant.")
    if n_sig == 0:
        print("No claim survives correction for the number of tests run.")
        best = df.loc[df["p"].idxmin()] if df["p"].notna().any() else None
        if best is not None:
            print(f"Closest: {best['claim']} at horizon {best['horizon']}, "
                  f"raw p {best['p']:.3f}, adjusted {best['p_adj']:.3f}.")

    # Demographics: say plainly why this one can never be settled here.
    far = dc.signal_panel(5, 10)
    ac = far.apply(lambda c: c.dropna().autocorr(1)).mean()
    n = len(far)
    print(f"\nA note on H4: the demographic signal autocorrelates at {ac:+.3f} "
          f"year on year.")
    print(f"Those {n} annual observations carry roughly "
          f"{n*(1-ac)/(1+ac):.1f} independent ones -- essentially a single")
    print("demographic epoch, the baby boom aging through. Even a significant")
    print("result would not generalise, because there is only one of them to see.")

    out = ROOT / "reports" / "claim_registry.csv"
    df.to_csv(out, index=False)
    print(f"\nwrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
