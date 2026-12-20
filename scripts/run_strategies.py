"""Evaluate the literature-backed signal set against volatility-adjusted buy-and-hold.

    python scripts/run_strategies.py --oos

Every variant tried is counted and fed to the Deflated Sharpe Ratio, so the
reported significance already prices in the size of the search. Nothing here is
selected on out-of-sample performance: the variant grid is fixed in `VARIANTS`
below before the out-of-sample period is touched.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signal_or_noise import data, evaluate, portfolio, signals, universe

PANEL_PKL = Path("data/_universe/panel_1d.pkl")
IS_END = "2023-07-01"     # frozen split: everything after is out of sample


def build_variants(closes, rets, funding):
    """The full grid of candidates. Its size is the DSR trial count."""
    out: dict[str, pd.DataFrame] = {}

    # S1 -- time-series momentum (Moskowitz/Ooi/Pedersen 2012; Liu & Tsyvinski 2021)
    for lb, sc in product((7, 14, 30, 60, 90), ("sign", "vol", "zscore")):
        out[f"S1_tsmom_{lb}_{sc}"] = signals.tsmom(closes, lb, scale=sc)

    # S2 -- cross-sectional momentum (Liu, Tsyvinski & Wu 2022)
    for lb, q, sk in product((7, 14, 30, 60), (0.2, 0.3), (0, 1)):
        out[f"S2_xsmom_{lb}_{q}_{sk}"] = signals.xsmom(closes, lb, q, sk)

    # S3 -- funding carry (Koijen/Moskowitz/Pedersen/Vrugt 2018)
    if funding is not None and not funding.empty:
        for w in (7, 21, 63):
            out[f"S3_carry_{w}"] = signals.funding_carry(funding, w)

    # S4 -- volatility targeting overlay (Moreira & Muir 2017; Harvey et al. 2018)
    for name in [k for k in list(out) if k.startswith(("S1_tsmom_30", "S2_xsmom_30", "S3_carry_21"))]:
        out[f"S4_voltgt_{name}"] = signals.vol_target(out[name], rets, 0.20, 30)

    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-n", type=int, default=25)
    ap.add_argument("--taker", type=float, default=0.0005)
    ap.add_argument("--slippage", type=float, default=0.0002)
    ap.add_argument("--no-funding", action="store_true")
    ap.add_argument("--oos", action="store_true", help="also report the frozen OOS period")
    ap.add_argument("--out", default="reports/strategies.csv")
    args = ap.parse_args()

    if not PANEL_PKL.exists():
        raise SystemExit(f"panel not built yet: {PANEL_PKL}")
    panel: universe.Panel = pickle.loads(PANEL_PKL.read_bytes())
    closes = panel.closes().ffill(limit=3)
    print(f"panel: {len(panel.symbols)} symbols, {len(closes)} days "
          f"{closes.index[0].date()} -> {closes.index[-1].date()}")

    # Point-in-time membership: never hold a coin outside the liquid universe.
    member = pd.DataFrame(False, index=closes.index, columns=closes.columns)
    for d in closes.index:
        sel = universe.select_at(panel, d, top_n=args.top_n)
        if sel:
            member.loc[d, sel] = True
    print(f"membership: mean {member.sum(axis=1).mean():.1f} symbols/day")

    rets = closes.pct_change(fill_method=None)

    funding = None
    if not args.no_funding:
        cols = {}
        for s in panel.symbols:
            try:
                f = data.load_funding(s, "2019-01-01", "2026-09-01")
                if len(f):
                    cols[s] = f["funding_rate"]
            except Exception as e:
                print(f"  funding unavailable {s}: {type(e).__name__}")
        if cols:
            funding = portfolio.daily_funding(pd.DataFrame(cols), closes.index)
            funding = funding.reindex(columns=closes.columns).fillna(0.0)
            print(f"funding: {len(cols)} symbols, mean {funding.stack().mean()*365*100:.2f}%/yr")

    variants = build_variants(closes, rets, funding)
    n_trials = len(variants)
    print(f"variants tried: {n_trials}")

    costs = portfolio.Costs(args.taker, args.slippage, apply_funding=funding is not None)

    # Benchmarks
    bench = {
        "BM_btc_bh": signals.buy_and_hold(closes, "BTCUSDT" if "BTCUSDT" in closes else None),
        "BM_ew_bh": signals.buy_and_hold(closes),
        "BM_btc_voltgt": signals.vol_targeted_bh(closes, "BTCUSDT" if "BTCUSDT" in closes else None),
        "BM_ew_voltgt": signals.vol_targeted_bh(closes),
    }

    all_ret: dict[str, pd.Series] = {}
    rows = []
    for name, sig in {**variants, **bench}.items():
        masked = portfolio.mask_to_universe(sig, member) if not name.startswith("BM_") else sig
        r = portfolio.backtest(masked, closes, funding, costs)
        all_ret[name] = r.returns
        s = r.summary()
        s["strategy"] = name
        rows.append(s)

    df = pd.DataFrame(rows).set_index("strategy")
    ret_mat = pd.DataFrame(all_ret)

    is_mask = ret_mat.index < pd.Timestamp(IS_END, tz="UTC")
    df["sharpe_is"] = ret_mat[is_mask].apply(evaluate.sharpe)
    df["sharpe_oos"] = ret_mat[~is_mask].apply(evaluate.sharpe)

    bench_ret = all_ret["BM_btc_voltgt"]
    strat_only = ret_mat[[c for c in ret_mat if not c.startswith("BM_")]]

    sr_var = float(np.var(strat_only.apply(evaluate.sharpe).dropna() / np.sqrt(365)))
    df["dsr"] = [
        evaluate.deflated_sharpe(ret_mat[c], n_trials, sr_variance=sr_var)["dsr"]
        for c in df.index
    ]
    df["t_stat"] = [evaluate.t_stat(ret_mat[c]) for c in df.index]

    pbo = evaluate.pbo_cscv(strat_only, n_splits=10)
    spa_all = evaluate.hansen_spa(strat_only, bench_ret, n_boot=1000)
    spa_oos = evaluate.hansen_spa(strat_only[~is_mask], bench_ret[~is_mask], n_boot=1000)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out)
    ret_mat.to_csv(args.out.replace(".csv", "_returns.csv"))

    pd.set_option("display.width", 240)
    cols = ["ann_return", "ann_vol", "sharpe", "sharpe_is", "sharpe_oos",
            "max_dd", "turnover", "cost_drag", "dsr", "t_stat"]
    print("\n" + "=" * 110)
    print("TOP 15 BY FULL-SAMPLE SHARPE")
    print(df.sort_values("sharpe", ascending=False)[cols].head(15).round(3).to_string())
    print("\nBENCHMARKS")
    print(df.loc[[c for c in df.index if c.startswith("BM_")], cols].round(3).to_string())

    print("\n" + "=" * 110)
    print(f"trials counted for DSR ........ {n_trials}")
    print(f"PBO (CSCV, {pbo['n_combos']} combos) ...... {pbo['pbo']:.3f}   "
          f"(noisy on one sample: sd ~0.25 -- read as a regime, not a probability)")
    print(f"Hansen SPA vs vol-adj BTC B&H . p = {spa_all['spa_p']:.4f}  best = {spa_all['best']}")
    print(f"  same, out-of-sample only .... p = {spa_oos['spa_p']:.4f}  best = {spa_oos['best']}")
    print(f"\nbenchmark to beat: BM_btc_voltgt  Sharpe = {evaluate.sharpe(bench_ret):.3f}")

    beat = df[(df.sharpe > evaluate.sharpe(bench_ret)) & (df.dsr > 0.95)]
    beat = beat[~beat.index.str.startswith("BM_")]
    print(f"\nvariants beating the benchmark AND clearing DSR>0.95: {len(beat)}")
    if len(beat):
        print(beat[cols].round(3).to_string())
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
