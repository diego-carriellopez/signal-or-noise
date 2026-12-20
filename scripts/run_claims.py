"""Sweep every pre-registered claim across assets, timeframes and thresholds.

    python scripts/run_claims.py --assets BTCUSDT ETHUSDT --tf 4h --surrogates 400

All p-values from the whole sweep are corrected together (Benjamini-Hochberg),
and the configuration count is printed, so the reader can see the size of the
search that produced any surviving result.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signal_or_noise import claims as C, data
from signal_or_noise.stats import Registry

DEFAULT_ASSETS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT"]
DEFAULT_THRESHOLDS = [0.03, 0.05, 0.08]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", nargs="+", default=DEFAULT_ASSETS)
    ap.add_argument("--tf", nargs="+", default=["4h"])
    ap.add_argument("--thresholds", nargs="+", type=float, default=DEFAULT_THRESHOLDS)
    ap.add_argument("--variant", default="structural",
                    help="structural (unbiased, default) | classic | course")
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default="2024-01-01")
    ap.add_argument("--surrogates", type=int, default=400)
    ap.add_argument("--kind", default="bootstrap", choices=["bootstrap", "iaaft"])
    ap.add_argument("--out", default="reports/claims.csv")
    args = ap.parse_args()

    reg = Registry()
    for asset in args.assets:
        for tf in args.tf:
            df = data.load_klines(asset, tf, args.start, args.end)
            if len(df) < 500:
                print(f"skip {asset} {tf}: only {len(df)} bars")
                continue
            print(f"\n{asset} {tf}  {len(df)} bars  {df.index[0].date()} -> {df.index[-1].date()}")
            for pct in args.thresholds:
                for claim in C.CLAIMS:
                    reg.n_configs_attempted += 1
                    r = C.evaluate(claim, df, asset, tf, pct, args.variant,
                                   n_surrogates=args.surrogates, kind=args.kind)
                    reg.add(r)
                    print(f"  {pct:.2f} {claim.key:32s} n={r.n:4d} "
                          f"obs={r.observed:8.4f} null={r.null_mean:8.4f} "
                          f"z={r.z:7.2f} p={r.p:.4f}")

    out = reg.finalise()
    if out.empty:
        print("no results")
        return 1
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    pd.set_option("display.width", 220)
    print(f"\n{'='*100}\nconfigurations run: {reg.n_configs_attempted}   "
          f"surrogates each: {args.surrogates} ({args.kind})   variant: {args.variant}")
    summary = (out.groupby("claim")
                  .agg(n_cfg=("observed", "size"),
                       median_obs=("observed", "median"),
                       median_null=("null_mean", "median"),
                       median_z=("z", "median"),
                       min_p_adj=("p_adj", "min"),
                       n_signif=("significant", "sum"))
                  .reset_index())
    print(summary.to_string(index=False))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
