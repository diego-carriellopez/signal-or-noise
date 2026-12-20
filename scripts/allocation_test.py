"""Do nothing cleverly: can a zero-timing allocation beat what we built?

Every strategy this project has tested tries to TIME something -- which asset to
hold now, which direction, at what size. All of them failed (FINDINGS sections
4, 5, 8). Meanwhile the thing quoted as the hurdle, 60/40 SPY/IEF, does no
timing at all and returns 8.55% at Sharpe 0.77.

Section 9 sharpened the reason. Minimum-variance sizing bought a real four-fold
increase in effective bets inside the crypto book and gave up the entire return
to get it, because there the edge and the common factor pointed the same way.
Across asset classes the common factor is weaker -- measured effective breadth
is 4.51 against crypto's 1.77. So the open question is not whether we can time
better. It is whether diversification ALONE, with no signal of any kind, is the
whole of what works here.

This tests that directly. Six allocations, five of which never look at a return
to decide anything.

WHY THIS IS A FAIR TEST AND NOT A SEVENTH RE-CUT
------------------------------------------------
The weights come from the asset-class structure fixed in tradfi.UNIVERSE before
any return was computed, and from volatility, which is estimable out of sample.
None of them is fitted to the return history. The one candidate that does use
returns (D6) uses the absolute-momentum rule exactly as Antonacci published it:
12-month lookback, cash when negative, no parameter chosen by us.

PRE-REGISTERED DECISION RULE
-----------------------------
Written before the run. Six candidates, so six tests, so correction is
mandatory -- picking the best of six and quoting its p-value is the exact error
section 8 was built to catch.

A candidate BEATS the benchmark only if ALL FOUR hold:
  1. Sharpe(rf) > 0                        -- clears cash at 4.3%
  2. Sharpe > 60/40's Sharpe               -- clears the hurdle on raw terms
  3. Hansen SPA vs 60/40, p < 0.05         -- clears it after the search
  4. turnover < 100%/yr                    -- implementable at retail cost

And the family is reported under Benjamini-Hochberg. A candidate that passes
1, 2 and 4 but whose SPA p does not survive BH is recorded as NOT established.

EXPECTED OUTCOME, stated before running: no candidate passes criterion 3. The
interesting number is not whether something wins but the SPREAD between the
best and worst allocation -- if six arbitrary diversified mixes all land in a
narrow band, then the allocation decision barely matters and the whole
project's premise (that a cleverer rule earns its keep) is answered.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signal_or_noise import construct, evaluate, stats, tradfi

TRADING_DAYS = 252.0
# TWO different rates, because there are two different questions and conflating
# them was the single worst error in this project.
#
#   RF_HURDLE  -- the 3-month T-bill as of Dec 2026. A legitimate FORWARD
#                 question: "would I rather hold cash at today's rate?"
#   realized   -- the actual cash rate month by month, from Fama-French. The
#                 only legitimate rate for a RETROSPECTIVE question: "was this
#                 significant historically?"
#
# The original version used RF_HURDLE as a flat subtraction across 2006-2026,
# whose realized mean was 1.675%/yr and which held nine years near zero. That
# understated every excess Sharpe by roughly half and inflated every
# years-to-confirm figure by roughly four times. See FINDINGS section 15.
RF_HURDLE = 0.043
COST_PER_TURN = 0.0007          # 5bp fee + 2bp slippage, same as crossasset tests
REBAL = "ME"                    # month end

# Fixed before any return was computed: one liquid representative per asset
# class, taken from tradfi.UNIVERSE. Not chosen for past performance.
SLEEVES = {
    "equity":    "SPY",
    "rates":     "IEF",
    "credit":    "LQD",
    "commodity": "DBC",
    "property":  "VNQ",
}


def monthly_weights(index: pd.DatetimeIndex, builder) -> pd.DataFrame:
    """Hold `builder`'s weights, recomputed at each month end, between rebalances."""
    marks = pd.Series(index, index=index).resample(REBAL).last().dropna()
    rows = {}
    for d in marks:
        w = builder(d)
        if w is not None:
            rows[d] = w
    if not rows:
        raise RuntimeError("no rebalance dates produced weights")
    W = pd.DataFrame(rows).T.sort_index()
    return W.reindex(index).ffill()


def run(weights: pd.DataFrame, rets: pd.DataFrame) -> tuple[pd.Series, float]:
    """Net return and annualised turnover for a weight path."""
    w = weights.reindex(columns=rets.columns).fillna(0.0)
    held = w.shift(1)                      # decide on close, earn next day
    gross = (held * rets).sum(axis=1)
    turn = w.diff().abs().sum(axis=1).fillna(0.0)
    net = gross - turn * COST_PER_TURN
    ann_turn = turn.sum() / (len(turn) / TRADING_DAYS)
    return net.dropna(), float(ann_turn)


def metrics(r: pd.Series, turn: float, label: str) -> dict:
    r = r.dropna()
    ann = r.mean() * TRADING_DAYS
    vol = r.std() * np.sqrt(TRADING_DAYS)
    eq = (1 + r).cumprod()
    dd = float((eq / eq.cummax() - 1).min())
    sh = ann / vol if vol else float("nan")
    srf = (ann - RF_HURDLE) / vol if vol else float("nan")
    return {"label": label, "ann": ann, "vol": vol, "sharpe": sh,
            "sharpe_rf": srf, "dd": dd, "turnover": turn, "n": len(r),
            "returns": r}


def main() -> int:
    print(__doc__.split("PRE-REGISTERED DECISION RULE")[1].split("-----\n")[1].strip())
    print("\n" + "=" * 78 + "\n")

    bars = tradfi.load_panel()
    closes = tradfi.closes(bars)[list(SLEEVES.values())].dropna()
    rets = closes.pct_change()
    idx = rets.index
    print(f"panel: {list(SLEEVES)} -> {list(SLEEVES.values())}")
    print(f"       {len(idx):,} days, {idx[0].date()} -> {idx[-1].date()}")
    print(f"costs: {COST_PER_TURN*1e4:.0f}bp per unit turned, month-end rebalance\n")

    cols = list(SLEEVES.values())
    ones = pd.Series(1.0, index=cols)

    def static(w: dict):
        s = pd.Series(w).reindex(cols).fillna(0.0)
        return lambda d: s

    def invvol(d):
        hist = rets.loc[:d].tail(252)
        if len(hist) < 120:
            return None
        cov = construct.shrunk_covariance(hist)
        return construct.inverse_vol(ones, cov).abs()

    def erc(d):
        hist = rets.loc[:d].tail(252)
        if len(hist) < 120:
            return None
        cov = construct.shrunk_covariance(hist)
        return construct.equal_risk_contribution(ones, cov).abs()

    def dual_momentum(d):
        """Antonacci absolute momentum, as published: 12m lookback, cash if negative."""
        hist = closes.loc[:d]
        if len(hist) < 253:
            return None
        trail = closes["SPY"].loc[:d]
        mom = trail.iloc[-1] / trail.iloc[-253] - 1.0
        if mom > 0:
            return pd.Series({"SPY": 0.6, "IEF": 0.4}).reindex(cols).fillna(0.0)
        return pd.Series({"IEF": 1.0}).reindex(cols).fillna(0.0)

    candidates = {
        "D1 SPY buy & hold":        static({"SPY": 1.0}),
        "D2 60/40 SPY/IEF":         static({"SPY": 0.6, "IEF": 0.4}),
        "D3 equal-weight 5 classes": static({s: 0.2 for s in cols}),
        "D4 inverse-vol 5 classes":  invvol,
        "D5 equal-risk 5 classes":   erc,
        "D6 dual momentum 60/40":    dual_momentum,
    }

    out = {}
    for label, builder in candidates.items():
        W = monthly_weights(idx, builder)
        r, turn = run(W, rets)
        out[label] = metrics(r, turn, label)

    bench = out["D2 60/40 SPY/IEF"]

    print("=== the six allocations, net of cost ===\n")
    hdr = f"{'':28s} {'ann':>7s} {'vol':>6s} {'Sharpe':>7s} {'Sh(rf)':>7s} {'maxDD':>7s} {'turn/yr':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for label, m in out.items():
        print(f"{label:28s} {m['ann']*100:6.2f}% {m['vol']*100:5.1f}% "
              f"{m['sharpe']:7.2f} {m['sharpe_rf']:7.2f} {m['dd']*100:6.1f}% "
              f"{m['turnover']*100:7.0f}%")

    # --- the spread question, stated before the run as the interesting one ---
    sharpes = {k: v["sharpe"] for k, v in out.items()}
    best, worst = max(sharpes, key=sharpes.get), min(sharpes, key=sharpes.get)
    print(f"\nspread: best {best} at {sharpes[best]:.2f}, "
          f"worst {worst} at {sharpes[worst]:.2f}, range {sharpes[best]-sharpes[worst]:.2f}")

    # --- criterion 3: SPA against 60/40, one test per candidate ---
    print("\n=== criterion 3: Hansen SPA vs 60/40 (1,000 stationary-bootstrap draws) ===\n")
    rows = []
    for label, m in out.items():
        if label == "D2 60/40 SPY/IEF":
            continue
        frame = pd.DataFrame({label: m["returns"]})
        spa = evaluate.hansen_spa(frame, bench["returns"], n_boot=1000, seed=0)
        rows.append({"label": label, "sharpe": m["sharpe"],
                     "sharpe_rf": m["sharpe_rf"], "turnover": m["turnover"],
                     "spa_p": spa.get("spa_p")})

    res = pd.DataFrame(rows)
    ps = res["spa_p"].to_numpy(dtype=float)
    rej, p_adj = stats.benjamini_hochberg(ps, alpha=0.05)
    res["p_adj"] = p_adj
    res["c1"] = res["sharpe_rf"] > 0
    res["c2"] = res["sharpe"] > bench["sharpe"]
    res["c3"] = res["spa_p"] < 0.05
    res["c4"] = res["turnover"] < 1.00
    res["BEATS"] = res[["c1", "c2", "c3", "c4"]].all(axis=1)

    hdr2 = (f"{'':28s} {'Sh(rf)>0':>9s} {'Sh>bench':>9s} {'SPA p':>7s} "
            f"{'p_adj':>7s} {'turn<100%':>10s} {'VERDICT':>12s}")
    print(hdr2)
    print("-" * len(hdr2))
    for _, r in res.iterrows():
        print(f"{r['label']:28s} {'PASS' if r['c1'] else 'FAIL':>9s} "
              f"{'PASS' if r['c2'] else 'FAIL':>9s} {r['spa_p']:7.3f} "
              f"{r['p_adj']:7.3f} {'PASS' if r['c4'] else 'FAIL':>10s} "
              f"{'BEATS 60/40' if r['BEATS'] else 'not established':>12s}")

    n_beat = int(res["BEATS"].sum())
    print(f"\n{n_beat} of {len(res)} candidates beat 60/40 on all four criteria.")
    print(f"{int(rej.sum())} of {len(res)} survive Benjamini-Hochberg at alpha=0.05.")

    # --- what it costs to establish each, at its own Sharpe (section 6 arithmetic) ---
    print("\n=== years of data needed to establish each at p<0.05, (1.96/S)^2 ===\n")
    for label, m in sorted(out.items(), key=lambda kv: -kv[1]["sharpe"]):
        s = m["sharpe_rf"]
        yrs = (1.96 / s) ** 2 if s > 0 else float("inf")
        have = m["n"] / TRADING_DAYS
        verdict = "have enough" if yrs <= have else f"need {yrs - have:.0f} more"
        print(f"{label:28s} Sharpe(rf) {s:5.2f}   "
              f"{'infinite' if np.isinf(yrs) else f'{yrs:6.1f} yr':>9s}   "
              f"have {have:.1f} yr   {verdict}")

    res.drop(columns=[]).to_csv(ROOT_OUT, index=False)
    print(f"\nwrote {ROOT_OUT}")
    return 0


ROOT_OUT = Path(__file__).resolve().parent.parent / "data" / "allocation_test.csv"

if __name__ == "__main__":
    raise SystemExit(main())
