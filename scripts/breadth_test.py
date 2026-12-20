"""Does trading a wider universe help, or does it only look like it does?

PRE-REGISTERED before any result was seen. Three configurations, fixed in
advance, no others tried:

    A  45 symbols, top 25   -- the baseline: what the agent runs today
    B 100 symbols, top 25   -- wider pool, same number of holdings
    C 100 symbols, top 50   -- wider pool, more holdings

The hypothesis is breadth, not selection. Per-asset attribution over the replay
showed the rank correlation of asset contribution between the first and second
half of the period is -0.06, so picking better assets has nothing to stand on.
What might stand up is more of them: the edge is under one percentage point per
bet, and the way that raises a Sharpe is more independent bets, not
better-chosen ones. B separates "a wider pool ranks liquidity better" from
"hold more names" (C).

Reported with Deflated Sharpe at n_trials=3 for this experiment, and again at
n_trials=45 -- the 42 variants the original audit searched plus these three --
because a result that only survives when you forget the earlier search is not a
result. Hansen SPA tests the whole set against the baseline: its null is that
no configuration beats A, which is the question actually being asked.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signal_or_noise import agent, data, evaluate, paper
from signal_or_noise.portfolio import metrics_from_returns

ROOT = Path(__file__).resolve().parent.parent
U = ROOT / "data" / "_universe"
START, END = "2024-01-01", "2026-11-30"

CONFIGS = [
    ("A_45_top25", U / "panel_1d.pkl", 25),
    ("B_100_top25", U / "panel_1d_wide.pkl", 25),
    ("C_100_top50", U / "panel_1d_wide.pkl", 50),
]


def funding_table(symbols, start, end) -> pd.DataFrame:
    cols = {}
    for s in symbols:
        try:
            f = data.load_funding(s, start, end)
        except Exception:
            continue
        if f is not None and not f.empty:
            cols[s] = f["funding_rate"].groupby(f.index.normalize()).sum()
    return pd.DataFrame(cols).sort_index() if cols else pd.DataFrame()


def run(name: str, panel_path: Path, top_n: int) -> pd.Series:
    panel = pickle.loads(panel_path.read_bytes())
    days = pd.date_range(START, END, freq="D", tz="UTC")
    fund = funding_table(panel.symbols, START, "2026-12-31")
    acct = paper.Account(initial=10_000.0, realised=10_000.0)
    for i, d in enumerate(days):
        rates = {}
        if not fund.empty:
            prior = fund.loc[fund.index <= d]
            if len(prior):
                rates = {k: v for k, v in prior.iloc[-1].items() if pd.notna(v)}
        try:
            agent.tick(acct, panel, top_n=top_n, asof=d, use_live=False,
                       mode="replay", reason="breadth-test", funding_rates=rates)
        except agent.TickRefused:
            pass
        if i % 180 == 0 and i:
            print(f"    {name} {d.date()} equity {acct.equity():,.0f}", flush=True)
    acct.save(U.parent / f"paper_breadth_{name}.json")
    eq = pd.Series({pd.Timestamp(h["date"]): h["equity"] for h in acct.history}).sort_index()
    return eq.pct_change().dropna().rename(name)


def main() -> int:
    missing = [str(p) for _, p, _ in CONFIGS if not p.exists()]
    if missing:
        print("missing panel(s): " + ", ".join(sorted(set(missing))), file=sys.stderr)
        return 2

    series = {}
    for name, path, top_n in CONFIGS:
        print(f"\n=== {name}: {path.name}, top {top_n} ===", flush=True)
        series[name] = run(name, path, top_n)

    df = pd.DataFrame(series).dropna(how="all")
    df.to_csv(ROOT / "reports" / "breadth_returns.csv")

    print("\n" + "=" * 74)
    print(f"{'config':14s} {'total':>8s} {'ann':>7s} {'vol':>7s} {'sharpe':>7s} {'maxdd':>8s} {'calmar':>7s}")
    for n in df.columns:
        r = df[n].dropna()
        m = metrics_from_returns(r)
        print(f"{n:14s} {((1+r).prod()-1)*100:7.1f}% {m['ann_return']*100:6.1f}% "
              f"{m['ann_vol']*100:6.1f}% {m['sharpe']:7.3f} {m['max_dd']*100:7.1f}% {m['calmar']:7.3f}")

    base = df["A_45_top25"]
    print("\n--- Deflated Sharpe (probability the true Sharpe clears the selection bar) ---")
    for n in df.columns:
        r = df[n].dropna()
        d3 = evaluate.deflated_sharpe(r, n_trials=3)
        d45 = evaluate.deflated_sharpe(r, n_trials=45)
        print(f"{n:14s} DSR(3 trials) {d3['dsr']:.3f}   DSR(45 trials) {d45['dsr']:.3f}")

    print("\n--- Hansen SPA: does anything here beat the baseline? ---")
    rivals = df[[c for c in df.columns if c != "A_45_top25"]]
    spa = evaluate.hansen_spa(rivals, base)
    print(f"best: {spa.get('best')}   SPA p = {spa.get('spa_p'):.3f}   n = {spa.get('n')}")
    print("p above 0.05 means the improvement is within what the search explains.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
