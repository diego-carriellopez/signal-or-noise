"""Prove the risk limits do not change the strategy.

signal_or_noise/risk.py claims its defaults are circuit breakers rather than control
inputs -- that they sit outside where this strategy actually operates, so adding
them leaves the forward track record a record of the SAME strategy. That claim
is only worth anything if it is checked.

This replays the full history with limits active, records every value the limits
care about, and exits non-zero if any of them ever bound. If it fails, the
limits are shaping the book and the record has silently become a record of
something else.
"""

from __future__ import annotations

import importlib.util
import pickle
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signal_or_noise import agent, paper, risk

ROOT = Path(__file__).resolve().parent.parent
PANEL = ROOT / "data" / "_universe" / "panel_1d.pkl"


def _run_agent():
    """Reuse run_agent's funding table so this replays the SAME path the live
    loop takes. Without the archive's real funding the equity curve here is not
    comparable to the account's, and a risk check on a path the agent never
    walks is not much of a check."""
    spec = importlib.util.spec_from_file_location("run_agent", ROOT / "scripts" / "run_agent.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    limits = risk.Limits()
    print("limits under test:")
    for f, v in (("max_position", limits.max_position), ("max_gross", limits.max_gross),
                 ("max_net", limits.max_net), ("halt_drawdown", limits.halt_drawdown),
                 ("max_daily_loss", limits.max_daily_loss)):
        print(f"  {f:16s} {v:.3f}")

    panel = pickle.loads(PANEL.read_bytes())
    acct = paper.Account(initial=10_000.0, realised=10_000.0)
    last = max(d.index[-1] for d in panel.bars.values())
    days = pd.date_range(pd.Timestamp("2024-01-01", tz="UTC"), last, freq="D", tz="UTC")
    print(f"\nreplaying {len(days)} days with limits active ...", flush=True)
    ra = _run_agent()
    fund = ra.funding_table(panel.symbols, str(days[0].date()),
                            str((days[-1] + pd.Timedelta(days=2)).date()))

    worst = {"position": 0.0, "gross": 0.0, "net": 0.0, "drawdown": 0.0, "daily": 0.0}
    breaches: list[str] = []
    prev_equity = acct.equity()
    ok = 0
    for d in days:
        rates = {}
        if not fund.empty:
            row = fund.loc[fund.index <= d]
            if len(row):
                rates = {k: v for k, v in row.iloc[-1].items() if pd.notna(v)}
        try:
            out = agent.tick(acct, panel, top_n=25, asof=d, use_live=False,
                             mode="replay", reason="risk-check", limits=limits,
                             funding_rates=rates)
        except agent.TickRefused:
            continue
        ok += 1
        eq = acct.equity()
        pos = max((abs(l.qty * acct.marks.get(s, l.entry)) / eq
                   for s, l in acct.positions.items()), default=0.0)
        worst["position"] = max(worst["position"], pos)
        worst["gross"] = max(worst["gross"], acct.gross_exposure() / eq)
        worst["net"] = max(worst["net"], abs(acct.net_exposure()) / eq)
        worst["drawdown"] = min(worst["drawdown"], risk.drawdown(eq, acct.high_water))
        if prev_equity > 0:
            worst["daily"] = min(worst["daily"], eq / prev_equity - 1.0)
        prev_equity = eq
        if out["risk_breaches"]:
            breaches += [f"{out['asof']}: {b}" for b in out["risk_breaches"]]
        if out["halted"]:
            breaches.append(f"{out['asof']}: HALTED -- {out['halt_reason']}")
            break

    print(f"replayed {ok} days, final equity {acct.equity():,.2f}\n")
    rows = [
        ("max |position|", worst["position"], limits.max_position, False),
        ("max gross",      worst["gross"],    limits.max_gross,    False),
        ("max |net|",      worst["net"],      limits.max_net,      False),
        ("worst drawdown", worst["drawdown"], -limits.halt_drawdown, True),
        ("worst 1-day",    worst["daily"],    -limits.max_daily_loss, True),
    ]
    print(f"{'measure':18s} {'observed':>10s} {'limit':>10s} {'headroom':>10s}")
    bound = False
    for name, obs, lim, negative in rows:
        if negative:
            head = (obs - lim)          # obs is negative; positive head = safe
            hit = obs <= lim
        else:
            head = lim - obs
            hit = obs >= lim
        bound |= hit
        print(f"{name:18s} {obs:10.4f} {lim:10.4f} {head:+10.4f}"
              f"{'   <-- BINDING' if hit else ''}")

    if breaches:
        print(f"\n{len(breaches)} breach events:")
        for b in breaches[:20]:
            print(f"  {b}")

    if bound or breaches:
        print("\nFAIL: a limit bound. The risk layer is changing the strategy, so "
              "the forward track record is no longer a record of the same thing.")
        return 1
    print("\nPASS: no limit ever bound. The risk layer is a pure circuit breaker "
          "on this strategy and the track record keeps its meaning.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
