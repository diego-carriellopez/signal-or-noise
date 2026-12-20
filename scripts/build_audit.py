#!/usr/bin/env python3
"""The deliverable: one track record, audited, as a page a client receives.

    python scripts/build_audit.py                        # the worked example
    python scripts/build_audit.py --series tsmom --trials 1
    python scripts/build_audit.py --csv returns.csv --trials 40 --name "Fund X"

The worked example audits Fama-French UMD from 1993 -- cross-sectional momentum
over the 33.8 years since Jegadeesh & Titman published it. That record is chosen
deliberately: its answer is settled in the literature, so a reader can check the
report against something other than our say-so. The same code path runs on a
client's CSV, and nothing in it knows which is which.

Two properties this report is built to have, because they are what makes it
worth paying for:

  * It never takes the claimed Sharpe at face value. Every number on the page is
    recomputed from the return series, and the de-smoothed Sharpe is the one
    every downstream test uses.
  * It says what it cannot say. A verdict of NOT ESTABLISHED is a statement
    about the evidence, not about the strategy, and the page says so in those
    words rather than in a footnote.

The arithmetic lives in `signal_or_noise/verify.py` and is exercised by
`tests/test_verify.py`; this script formats it and adds nothing.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from signal_or_noise import aqr, french, verify
from build_poc import HEAD

ROOT = Path(__file__).resolve().parent.parent
PPY = 12.0


# --- measurement ------------------------------------------------------------

def measure(r: pd.Series, name: str, n_trials: int, source: str,
            benchmark: pd.Series | None = None,
            benchmark_name: str = "") -> dict:
    """Recompute every input from the return series. Nothing is taken on trust.

    If a `benchmark` is supplied the record is audited twice: once standalone,
    and once on the excess over the benchmark. That second pass is not a
    refinement, it is the question a client actually has. The floor tests
    whether a Sharpe is distinguishable from ZERO, and for a long-equity fund
    in a bull market that bar is trivial -- MTUM clears it standalone while
    carrying a beta of +0.99 and a LOWER Sharpe than SPY itself. See FINDINGS
    section 22: this leg exists because running the tool on five real ETFs
    exposed the gap.
    """
    r = pd.Series(r).dropna().astype(float)
    if len(r) < 24:
        raise SystemExit(f"{name}: {len(r)} months is too short to audit")
    if abs(r).max() > 1.0:                 # percent, not fraction
        r = r / 100.0
    if not (r.std() > 0):
        # A constant series has no Sharpe, and every downstream figure would be
        # NaN rendered as a number. The case is reachable from a client CSV and
        # from a fund that exactly replicates its own benchmark, so it gets a
        # message rather than a page full of nan.
        raise ValueError(
            f"{name}: the returns have zero variance over {len(r)} months, "
            f"so there is no Sharpe to audit")
    sr = float(r.mean() / r.std() * np.sqrt(PPY))
    rec = verify.TrackRecord(
        name=name,
        years=len(r) / PPY,
        sharpe=sr,
        n_trials=int(n_trials),
        periods_per_year=PPY,
        skew=float(r.skew()),
        kurtosis=float(r.kurtosis() + 3.0),      # pandas gives excess
        autocorr=float(r.autocorr(1)),
        note=source,
    )
    a = verify.assess(rec)
    eq = (1.0 + r).cumprod()
    dd = float((eq / eq.cummax() - 1.0).min())
    out = {
        "name": name, "source": source, "trials": int(n_trials),
        "first": r.index[0].strftime("%Y-%m"), "last": r.index[-1].strftime("%Y-%m"),
        "months": int(len(r)), "years": round(len(r) / PPY, 1),
        "sharpe_raw": round(sr, 3),
        "sharpe_desmoothed": round(float(a.sharpe_corrected), 3),
        "inflation": round(float(a.smoothing["inflation"]), 4),
        "autocorr": round(float(r.autocorr(1)), 4),
        "skew": round(float(r.skew()), 2),
        "kurtosis": round(float(r.kurtosis() + 3.0), 1),
        "ann_return": round(float((1 + r).prod() ** (PPY / len(r)) - 1), 4),
        "ann_vol": round(float(r.std() * np.sqrt(PPY)), 4),
        "max_dd": round(dd, 4),
        "worst_month": round(float(r.min()), 4),
        "hit_rate": round(float((r > 0).mean()), 3),
        "floor": round(float(a.mde), 3),
        "floor_one_sided": round(float(a.mde_one_sided), 3),
        "benchmark": round(float(a.benchmark), 3),
        "dsr": round(float(a.dsr["dsr"]), 4),
        "haircut": round(float(a.haircut["sharpe_adj"]), 3),
        "haircut_pct": round(float(a.haircut["haircut"]), 3),
        "years_needed": round(float(a.years_needed), 1),
        "years_short": round(float(a.years_short), 1),
        "verdict": a.verdict,
        "reasons": list(a.reasons),
        # How much trial count the verdict can absorb before it flips. The
        # trial count is the one input nobody can verify, so reporting the
        # verdict's tolerance for it beats arguing about the value.
        "breaks_at": verify.breaking_trial_count(
            len(r) / PPY, float(a.sharpe_corrected)),
    }
    if benchmark is not None:
        b = pd.Series(benchmark).dropna().astype(float)
        if abs(b).max() > 1.0:
            b = b / 100.0
        # Align on the calendar month, not the timestamp. Ken French's series is
        # tz-naive month-end, Tiingo's is tz-aware UTC month-end, and a plain
        # reindex silently returns nothing -- which is how this leg first
        # appeared to be unsupported for UMD rather than merely misaligned.
        rp = r.copy(); rp.index = r.index.tz_localize(None).to_period("M")
        bp = b.copy(); bp.index = b.index.tz_localize(None).to_period("M")
        shared = rp.index.intersection(bp.index)
        both, b = rp.loc[shared], bp.loc[shared]
        if len(both) >= 24:
            ex = both - b
            try:
                eb = measure(ex, f"{name} minus {benchmark_name or 'benchmark'}",
                             n_trials, source)
            except ValueError:
                # The record tracks its benchmark exactly. There is no excess to
                # audit, and saying so is the answer.
                out["benchmark_name"] = benchmark_name or "benchmark"
                out["benchmark_months"] = int(len(both))
                out["benchmark_sharpe"] = round(
                    float(b.mean() / b.std() * np.sqrt(PPY)), 3)
                out["beta"] = round(
                    float(np.cov(both, b)[0, 1] / np.var(b, ddof=1)), 2)
                out["excess_sharpe"] = 0.0
                out["excess_floor"] = float("nan")
                out["excess_years_needed"] = float("inf")
                out["excess_verdict"] = "NOT ESTABLISHED"
                out["excess_identical"] = True
                return out
            out["benchmark_name"] = benchmark_name or "benchmark"
            out["benchmark_months"] = int(len(both))
            out["benchmark_sharpe"] = round(
                float(b.mean() / b.std() * np.sqrt(PPY)), 3)
            out["beta"] = round(
                float(np.cov(both, b)[0, 1] / np.var(b, ddof=1)), 2)
            out["excess_sharpe"] = eb["sharpe_desmoothed"]
            out["excess_floor"] = eb["floor"]
            out["excess_years_needed"] = eb["years_needed"]
            out["excess_verdict"] = eb["verdict"]
    return out


# --- the page ---------------------------------------------------------------

VERDICT_COLOR = {"ESTABLISHED": "var(--good)",
                 "NOT ESTABLISHED": "var(--warning)",
                 "IMPLAUSIBLE": "var(--critical)"}


def pct(x: float) -> str:
    return f"{x * 100:+.1f}%"


def render(d: dict) -> str:
    colour = VERDICT_COLOR.get(d["verdict"], "var(--text-secondary)")
    reasons = "".join(f"<li>{r}</li>" for r in d["reasons"]) or \
        "<li>No adjustment materially changed the claim.</li>"

    chain = [
        ("Sharpe as the return series implies it",
         f"{d['sharpe_raw']:+.3f}",
         "Recomputed from the monthly returns, not taken from the factsheet."),
        ("after de-smoothing (Lo 2002)",
         f"{d['sharpe_desmoothed']:+.3f}",
         f"Lag-1 autocorrelation of {d['autocorr']:+.3f} inflates an annualised "
         f"Sharpe by {(d['inflation'] - 1) * 100:.1f}%. Every test below uses "
         f"the corrected figure."),
        ("the detection floor it must clear",
         f"{d['floor']:.3f}",
         f"The smallest true Sharpe that {d['years']} years of monthly data and "
         f"{d['trials']} stated trial(s) could distinguish from zero at 80% power, "
         f"5% two-sided."),
        ("the selection benchmark",
         f"{d['benchmark']:.3f}",
         f"What the best of {d['trials']} pure-noise strategies would have scored "
         f"over the same span. A claim below this line is indistinguishable from "
         f"having searched."),
        ("deflated Sharpe probability",
         f"{d['dsr']:.3f}",
         "Bailey &amp; L&oacute;pez de Prado (2014), adjusted for this record's own "
         f"skew ({d['skew']:+.2f}) and kurtosis ({d['kurtosis']:.1f}). "
         "Above 0.95 is the usual bar."),
        ("Sharpe after a Bonferroni haircut",
         f"{d['haircut']:+.3f}",
         "Harvey &amp; Liu (2015): what survives once the trial count is charged for."),
    ]
    rows = "".join(
        f"<tr><td>{n}</td><td class='num'><b>{v}</b></td>"
        f"<td class='note'>{w}</td></tr>" for n, v, w in chain)

    if "excess_verdict" in d:
        bcol = VERDICT_COLOR.get(d["excess_verdict"], "var(--text-secondary)")
        floor_ex = ("not applicable" if d.get("excess_identical")
                    or not np.isfinite(d["excess_floor"])
                    else f"{d['excess_floor']:.3f}")
        need_ex = ("never -- this record is its benchmark, to the month"
                   if d.get("excess_identical") else
                   "never -- the excess is negative, so no length of track "
                   "record would confirm it"
                   if not np.isfinite(d["excess_years_needed"])
                   else f"{d['excess_years_needed']:.1f}")
        agree = ("Both legs agree." if d["excess_verdict"] == d["verdict"] else
                 "<b>The two legs disagree, and the second one is the answer.</b>")
        bench_card = f'''
<section class="card" style="border-left:4px solid {bcol}">
  <h2>Against its benchmark</h2>
  <p>The verdict above asks whether this record's Sharpe can be distinguished
  from <em>zero</em>. For anything carrying market exposure that is the wrong
  question, and an easy bar: over {d['benchmark_months']} shared months this
  record has a beta of <b>{d['beta']:+.2f}</b> to {d['benchmark_name']}, whose
  own Sharpe over the same span was <b>{d['benchmark_sharpe']:+.3f}</b>
  against the record's {d['sharpe_raw']:+.3f}.</p>
  <table>
    <tr><td>Sharpe of the excess over {d['benchmark_name']}</td>
        <td class="num"><b>{d['excess_sharpe']:+.3f}</b></td></tr>
    <tr><td>Detection floor for that excess</td>
        <td class="num">{floor_ex}</td></tr>
    <tr><td>Years needed to confirm it</td>
        <td class="num">{need_ex}</td></tr>
    <tr><td>Verdict on the excess</td>
        <td class="num" style="color:{bcol}"><b>{d['excess_verdict']}</b></td></tr>
  </table>
  <p>{agree} A fund can be a perfectly good holding and still have no
  measurable edge over the index it tracks; this line says which of the two
  claims the returns support.</p>
</section>'''
    else:
        bench_card = ("<section class='card'><h2>Against its benchmark</h2>"
                      "<p class='note'>No benchmark was supplied, so this report "
                      "tests only whether the Sharpe is distinguishable from zero. "
                      "For any record carrying market exposure that is the easier "
                      "of the two questions, and usually not the one being asked. "
                      "Re-run with <code>--benchmark</code> to add the second leg."
                      "</p></section>")

    bk = d.get("breaks_at")
    if bk is None:
        fragility_card = (
            "<section class='card'><h2>How much search it can absorb</h2>"
            "<p>None. This record is below its floor at a trial count of "
            "<b>one</b>, which is the most generous count there is, so there "
            "is no search to charge for and nothing for a higher count to "
            "take away.</p></section>")
    else:
        verdict_word = ("survives" if bk > 100 else "breaks")
        tone = "var(--good)" if bk > 100 else "var(--critical)"
        fragility_card = f'''
<section class="card" style="border-left:4px solid {tone}">
  <h2>How much search it can absorb</h2>
  <p>The trial count is the one figure nobody can check, and every number in
  this report scales with it. Rather than argue about the value, here is how
  much the verdict can take:</p>
  <p style="font-size:30px;line-height:1.1;margin:.3em 0;color:{tone}">
    <b>{bk:,}</b></p>
  <p>That is the number of strategies someone would have had to try before
  this record stops clearing its floor. Audited at <b>one</b> trial it reads
  {d['verdict']}; at <b>{bk:,}</b> it does not.</p>
  <p class="note">For scale: the published UMD factor, over 66 years before
  its paper, breaks at 10. AQR's time-series momentum factor over its 27
  pre-publication years survives past 16,000. A record that {verdict_word}
  realistic amounts of searching is a different object from one that does not,
  and the two are indistinguishable when both are audited at a count of one.</p>
</section>'''

    one_trial = ("<p class='note'><b>Two of those rows are zero by construction.</b> "
                 "At a stated trial count of one there is no search to charge for, so "
                 "the selection benchmark and the Bonferroni haircut both vanish. They "
                 "are shown anyway because this is the most generous reading available: "
                 "the record is being judged as if it were the only strategy ever "
                 "considered, and the verdict below is what it gets on that basis. Any "
                 "honest trial count above one makes it worse, never better.</p>"
                 if d["trials"] <= 1 else "")

    short = (f"It is <b>{d['years_short']} years short</b>: confirming a Sharpe of "
             f"{d['sharpe_desmoothed']:+.3f} at this trial count needs "
             f"<b>{d['years_needed']} years</b> and the record has "
             f"<b>{d['years']}</b>."
             if d["years_short"] > 0 else
             f"It has the <b>{d['years_needed']} years</b> the claim requires, and "
             f"more: {d['years']}.")

    return f"""{HEAD}
<div class="viz-root"><main>

<h1>Audit of a track record</h1>
<p class="lede">{d['name']} &middot; {d['first']} to {d['last']} &middot;
{d['months']} monthly observations &middot; prepared {date.today():%-d %B %Y}</p>

<section class="card" style="border-left:4px solid {colour}">
  <h2>Verdict</h2>
  <p style="font-size:30px;line-height:1.1;margin:.2em 0;color:{colour}">
    <b>{d['verdict']}</b></p>
  <p>On {d['years']} years of monthly returns, at a stated trial count of
  {d['trials']}, this record
  {'<b>clears</b>' if d['verdict'] == 'ESTABLISHED' else '<b>does not clear</b>'}
  the smallest effect its own length could detect. {short}</p>
  <ul>{reasons}</ul>
</section>

<section class="card">
  <h2>What was audited</h2>
  <table>
    <tr><td>Source of the returns</td><td class="num">{d['source']}</td></tr>
    <tr><td>Trial count as stated</td><td class="num">{d['trials']}</td></tr>
    <tr><td>Annualised return</td><td class="num">{pct(d['ann_return'])}</td></tr>
    <tr><td>Annualised volatility</td><td class="num">{d['ann_vol'] * 100:.1f}%</td></tr>
    <tr><td>Worst month</td><td class="num">{pct(d['worst_month'])}</td></tr>
    <tr><td>Maximum drawdown</td><td class="num">{pct(d['max_dd'])}</td></tr>
    <tr><td>Months positive</td><td class="num">{d['hit_rate'] * 100:.0f}%</td></tr>
  </table>
  <p class="note">The trial count is the one input we cannot verify. It is
  whatever the manager states, and every number below scales with it: this
  report is only as honest as that figure. Where it was not stated, we assume
  one, which is the most generous reading available.</p>
</section>

<section class="card">
  <h2>The arithmetic, in the order it is applied</h2>
  <table><thead><tr><th>step</th><th class="num">value</th><th>why</th></tr></thead>
  <tbody>{rows}</tbody></table>
  {one_trial}
</section>

{fragility_card}

{bench_card}

<section class="card">
  <h2>What this report does not say</h2>
  <p>A verdict of <b>NOT ESTABLISHED</b> is a statement about the
  <em>evidence</em>, not about the strategy. It means the record is too short,
  or the search behind it too wide, for its result to be separated from luck at
  a conventional standard. The strategy may well work. This report cannot tell
  you that it does, and neither can anyone reading the same returns.</p>
  <p>Specifically, this report makes no claim about: the manager's skill or
  honesty; whether the returns are reproducible in future; execution cost,
  capacity or slippage, none of which appear in a monthly return series;
  operational, counterparty or custody risk; or whether the investment is
  suitable for you. It is a measurement, not advice, and it is not a
  recommendation to invest or to refrain from investing.</p>
  <p class="note">Method: Bailey &amp; L&oacute;pez de Prado (2014) deflated
  Sharpe; Lo (2002) autocorrelation correction; Harvey &amp; Liu (2015)
  Bonferroni haircut; power calculation at 80%, &alpha;=5% two-sided. The code
  that produced every figure on this page is
  <code>signal_or_noise/verify.py</code>, and it is the same code that returned
  NOT ESTABLISHED on this project's own strategies.</p>
</section>

</main></div></body></html>"""


# --- entry point ------------------------------------------------------------

SERIES = {
    "umd": ("Fama-French UMD, since publication",
            "Kenneth French data library, monthly",
            lambda: french.momentum().loc["1993-01":]),
    "umd-full": ("Fama-French UMD, full history",
                 "Kenneth French data library, monthly",
                 lambda: french.momentum()),
    "umd-pre": ("Fama-French UMD, to publication",
                "Kenneth French data library, monthly",
                lambda: french.momentum().loc[:"1992-12"]),
    "tsmom-pre": ("AQR TSMOM, to publication",
                  "AQR time-series momentum factors, monthly",
                  lambda: aqr.tsmom()["TSMOM"].loc[:"2011-12"]),
    "tsmom": ("AQR TSMOM, since publication",
              "AQR time-series momentum factors, monthly",
              lambda: aqr.tsmom()["TSMOM"].loc["2012-01":]),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--series", choices=sorted(SERIES), default="umd")
    ap.add_argument("--csv", help="a CSV with a date column and a return column")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--benchmark", metavar="TICKER",
                    help="audit the excess over this benchmark too, e.g. SPY. "
                         "Needs a Tiingo token; see signal_or_noise/tradfi.py.")
    ap.add_argument("--name")
    ap.add_argument("--source")
    ap.add_argument("--out", default="docs/audit-example.html")
    args = ap.parse_args(argv)

    if args.csv:
        raw = pd.read_csv(args.csv, index_col=0, parse_dates=True).iloc[:, 0]
        name = args.name or Path(args.csv).stem
        source = args.source or f"client CSV, {Path(args.csv).name}"
    else:
        name, source, load = SERIES[args.series]
        raw, name = load(), args.name or name
        source = args.source or source

    bench = bench_name = None
    if args.benchmark:
        from signal_or_noise import tradfi
        px = tradfi.load_daily(args.benchmark, start="2000-01-01")["close"]
        bench = px.resample("ME").last().pct_change().dropna()
        bench_name = args.benchmark

    d = measure(raw, name, args.trials, source,
                benchmark=bench, benchmark_name=bench_name or "")
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(d), encoding="utf-8")

    print(json.dumps({k: v for k, v in d.items() if k != "reasons"}, indent=2))
    for r in d["reasons"]:
        print(f"  - {r}")
    print(f"\n{out}  ({out.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
