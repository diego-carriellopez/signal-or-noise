"""How much money can this strategy actually run?

A flat slippage assumption makes a strategy look identical at every size, which
hides the question that decides whether it is a hobby or a business. Weights
here are a fraction of equity, so GROSS return does not depend on account size,
while market impact grows as the square root of participation -- so net return
falls with size and crosses zero somewhere. That crossing point is capacity.

Method
------
Replay once at the live account's size to get the actual sequence of trades.
Trade notionals scale linearly with AUM, so the whole capacity curve follows
analytically from that one replay:

    cost(A) = sum_i  n_i * (A/A0) * [ fee + half_spread_i
                                      + eta * sigma_i * sqrt(n_i (A/A0) / adv_i) ]

Expressed as a fraction of A, the fee and spread terms are constant in A and the
impact term grows as sqrt(A). Gross return is recovered from the observed net
return plus the flat 7bp the replay actually charged.

What this does NOT model
------------------------
Above the participation cap the strategy could not execute its book at all, and
would hold something different -- a smaller, more liquid, worse-performing
portfolio. That feedback is not modelled, so capacity beyond the point where the
cap first binds is optimistic. The script reports where that happens.

eta, the impact coefficient, is the one free parameter. The literature puts it
near 1. Results are reported across a range because a capacity figure quoted
without that sensitivity is false precision.
"""

from __future__ import annotations

import importlib.util
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signal_or_noise import agent, execution, paper

ROOT = Path(__file__).resolve().parent.parent
PANEL = ROOT / "data" / "_universe" / "panel_1d.pkl"
A0 = 10_000.0
FLAT_RATE = paper.TAKER_FEE + paper.SLIPPAGE      # what the replay charged


def replay() -> tuple[paper.Account, float]:
    panel = pickle.loads(PANEL.read_bytes())
    spec = importlib.util.spec_from_file_location("run_agent", ROOT / "scripts" / "run_agent.py")
    ra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ra)

    acct = paper.Account(initial=A0, realised=A0)
    last = max(d.index[-1] for d in panel.bars.values())
    days = pd.date_range(pd.Timestamp("2024-01-01", tz="UTC"), last, freq="D", tz="UTC")
    fund = ra.funding_table(panel.symbols, str(days[0].date()),
                            str((days[-1] + pd.Timedelta(days=2)).date()))
    for d in days:
        rates = {}
        if not fund.empty:
            row = fund.loc[fund.index <= d]
            if len(row):
                rates = {k: v for k, v in row.iloc[-1].items() if pd.notna(v)}
        try:
            agent.tick(acct, panel, top_n=25, asof=d, use_live=False, mode="replay",
                       reason="capacity", funding_rates=rates)
        except agent.TickRefused:
            continue
    years = (days[-1] - days[0]).days / 365.25
    return acct, years


def main() -> int:
    print(__doc__.split("Method")[0].strip())
    print("\n" + "=" * 74)

    panel = pickle.loads(PANEL.read_bytes())
    cal = execution.calibrate(panel)
    acct, years = replay()

    fills = pd.DataFrame(acct.fills)
    fills["abs_notional"] = fills["notional"].abs()
    traded = fills.groupby("symbol")["abs_notional"].sum()
    net_ann = (acct.equity() / A0) ** (1 / years) - 1
    # Back out gross: the replay charged a flat 7bp on every notional traded.
    flat_cost_frac = float(traded.sum()) * FLAT_RATE / A0
    gross_ann = net_ann + flat_cost_frac / years

    print(f"\nreplay: {acct.ticks} ticks over {years:.2f} years, "
          f"equity {acct.equity():,.2f} from {A0:,.0f}")
    print(f"  net return      {net_ann*100:+6.2f}%/yr  (as charged: flat {FLAT_RATE*1e4:.0f}bp)")
    print(f"  total traded    ${traded.sum():,.0f} notional over {len(fills):,} fills")
    print(f"  turnover        {traded.sum()/A0/years*100:,.0f}%/yr of equity")
    print(f"  gross return    {gross_ann*100:+6.2f}%/yr  (before any execution cost)")

    # Per-symbol inputs, aligned to what was actually traded.
    #
    # A symbol that stopped trading has ADV of *zero*, not NaN -- the median of
    # a column of zeros is zero. A fillna() guard misses that entirely and the
    # sqrt(notional/adv) term goes to infinity, which is how the first run of
    # this script reported -inf return at every size. Guard on "not positive",
    # not on "is null".
    j = cal.reindex(traded.index)
    med = {"adv_usd": float(cal.loc[cal["adv_usd"] > 0, "adv_usd"].median()),
           "sigma_daily": float(cal["sigma_daily"].median()),
           "half_spread": float(cal["half_spread"].median())}
    unusable = ~(j["adv_usd"] > 0) | ~(j["sigma_daily"] > 0) | j["half_spread"].isna()
    if unusable.any():
        names = ", ".join(sorted(j.index[unusable])[:8])
        print(f"\n  {int(unusable.sum())} traded symbols have no usable liquidity "
              f"(stopped trading): {names}")
        print(f"  substituting universe medians -- ADV ${med['adv_usd']/1e6:,.0f}m, "
              f"sigma {med['sigma_daily']:.4f}, half-spread {med['half_spread']*1e4:.2f}bp.")
        print(f"  They are {traded[unusable].sum()/traded.sum()*100:.1f}% of notional traded, "
              f"so this substitution does not drive the result.")
        for col, v in med.items():
            j.loc[unusable, col] = v

    # Per-symbol average trade size, needed because impact is concave: charging
    # it on the summed notional would understate the cost of many small trades.
    n_trades = fills.groupby("symbol")["abs_notional"].count().reindex(traded.index)
    avg_trade = (traded / n_trades).fillna(0.0)

    print("\n" + "=" * 74)
    print("CAPACITY: net return by account size and impact coefficient\n")
    aums = [1e4, 1e5, 1e6, 1e7, 3e7, 1e8, 3e8, 1e9]
    etas = [0.5, 1.0, 1.5]
    hdr = "        AUM  " + "".join(f"   eta={e:<4}" for e in etas) + "   max participation"
    print(hdr)
    print("-" * len(hdr))
    first_cap_breach = None
    for A in aums:
        scale = A / A0
        cells = []
        for eta in etas:
            model = execution.CostModel(taker_fee=paper.TAKER_FEE, eta=eta)
            # Impact is evaluated per TRADE, then multiplied by the trade count.
            rate = (model.taker_fee + j["half_spread"]
                    + eta * j["sigma_daily"] * np.sqrt((avg_trade * scale) / j["adv_usd"]))
            cost_frac = float((traded * scale * rate).sum()) / A
            cells.append(gross_ann - cost_frac / years)
        part = float(((avg_trade * scale) / j["adv_usd"]).max())
        if part > 0.10 and first_cap_breach is None:
            first_cap_breach = A
        print(f"  ${A:>11,.0f}  " + "".join(f"  {c*100:+7.2f}%" for c in cells)
              + f"        {part*100:8.3f}%"
              + ("  <-- over 10% cap" if part > 0.10 else ""))

    # Where does net cross zero, at eta = 1?
    model = execution.CostModel(taker_fee=paper.TAKER_FEE, eta=1.0)
    def net_at(A: float) -> float:
        scale = A / A0
        rate = (model.taker_fee + j["half_spread"]
                + 1.0 * j["sigma_daily"] * np.sqrt((avg_trade * scale) / j["adv_usd"]))
        return gross_ann - float((traded * scale * rate).sum()) / A / years

    lo, hi = 1e4, 1e12
    if net_at(lo) > 0:
        for _ in range(80):
            mid = np.sqrt(lo * hi)
            if net_at(mid) > 0:
                lo = mid
            else:
                hi = mid
        print(f"\nBreak-even capacity at eta=1: about ${lo:,.0f}")
    else:
        print("\nAlready unprofitable at the smallest size tested.")

    if first_cap_breach:
        print(f"The 10%-of-volume participation cap first binds at "
              f"${first_cap_breach:,.0f};")
        print("beyond that the book could not be executed as held, so figures "
              "above it are optimistic.")

    out = ROOT / "reports" / "capacity.csv"
    pd.DataFrame({"symbol": traded.index, "traded_usd": traded.values,
                  "n_trades": n_trades.values, "avg_trade_usd": avg_trade.values,
                  "adv_usd": j["adv_usd"].values, "sigma_daily": j["sigma_daily"].values,
                  "half_spread": j["half_spread"].values}).to_csv(out, index=False)
    print(f"\nwrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
