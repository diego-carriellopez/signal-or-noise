#!/usr/bin/env python3
"""Build docs/poc.html -- the POC you can actually hand to someone.

The page reimplements the arithmetic in JavaScript so it runs with no server
and no install: open the file, type three numbers, get a verdict. Reimplementing
math is how two versions silently drift apart, so this script computes
REFERENCE VECTORS in Python and bakes them into the page, and the page checks
itself against them on load and says so in the corner. If the two ever
disagree the badge goes red in front of whoever is holding the laptop.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from signal_or_noise.verify import (REFERENCE, TrackRecord, assess,
                             autocorrelation_inflation, bonferroni_haircut,
                             deflated_sharpe_from_moments,
                             minimum_detectable_sharpe, selection_benchmark,
                             years_to_confirm)

ROOT = Path(__file__).resolve().parent.parent
TOL = 1e-5     # the JS normal quantile is Acklam's; verdicts never turn on 1e-5

DEMO = [
    ("The three-year wonder", 3.0, 1.2, 50, 12.0, 0.0, 0.0, 3.0, "illustrative"),
    ("The quiet credit fund", 7.0, 1.8, 10, 12.0, 0.45, -1.2, 8.0, "illustrative"),
    ("The quant shop's best book", 5.0, 2.1, 5000, 12.0, 0.0, 0.0, 3.0, "illustrative"),
    ("The long boring one", 22.0, 0.9, 2, 12.0, 0.0, 0.0, 3.0, "illustrative"),
    ("60/40 SPY/IEF", 20.8, 0.75, 1, 12.0, 0.0, 0.0, 3.0, "measured here"),
    ("Crypto perps agent", 2.9, 0.48, 32, 12.0, 0.0, 0.0, 3.0, "measured here"),
    ("ATOM market making", 0.09, 184.0, 9, 252.0, 0.0, 0.0, 3.0, "our own error"),
    # Records whose answer the field already agrees on. Measured, not chosen:
    # the moments come from the published series themselves, and
    # tests/test_decay.py re-derives every number here from the cached data.
    # Split at each paper's publication date, fixed before anyone looked.
    ("UMD, 1927-1992", 66.0, 0.537, 1, 12.0, 0.085, -3.89, 40.7, "known answer"),
    ("UMD, 1993-2026", 33.8, 0.284, 1, 12.0, 0.028, -1.41, 12.4, "known answer"),
    ("AQR TSMOM, 1985-2011", 27.0, 1.343, 1, 12.0, 0.030, -0.13, 3.2, "known answer"),
    ("AQR TSMOM, 2012-2026", 14.4, 0.384, 1, 12.0, -0.020, 0.27, 3.8, "known answer"),
    ("our own xsmom, 1926-1992", 66.5, 0.494, 3, 12.0, 0.143, -3.55, 40.1, "known answer"),
]


def vectors() -> list[dict]:
    """Python's answers, for the page to check itself against."""
    out = []
    for nm, y, s, n, pp, ac, sk, ku, tag in DEMO:
        rec = TrackRecord(nm, y, s, n, pp, sk, ku, ac)
        a = assess(rec)
        out.append({
            "name": nm, "tag": tag, "years": y, "sharpe": s, "trials": n,
            "ppy": pp, "autocorr": ac, "skew": sk, "kurtosis": ku,
            "mde": a.mde, "mde1": a.mde_one_sided, "bench": a.benchmark,
            "dsr": a.dsr.get("dsr"), "haircut": a.haircut["haircut"],
            "adj": a.haircut["sharpe_adj"], "infl": a.smoothing["inflation"],
            "need": None if not np.isfinite(a.years_needed) else a.years_needed,
            "corrected": a.sharpe_corrected, "verdict": a.verdict,
            "reasons": a.reasons,
        })
    # A grid too, so the check covers more than the seven on display.
    for y in (1.0, 2.5, 7.0, 20.0):
        for n in (1, 30, 2000):
            for ac in (0.0, 0.35):
                s = 1.1
                infl = autocorrelation_inflation(ac, 12.0)["inflation"]
                sc = s / infl
                nd = years_to_confirm(sc, n, 12.0)
                out.append({
                    "name": f"grid y{y} n{n} a{ac}", "tag": "grid",
                    "years": y, "sharpe": s, "trials": n, "ppy": 12.0,
                    "autocorr": ac, "skew": 0.0, "kurtosis": 3.0,
                    "mde": minimum_detectable_sharpe(y, n, 12.0),
                    "mde1": minimum_detectable_sharpe(y, n, 12.0, two_sided=False),
                    "bench": selection_benchmark(n, y * 12.0, 12.0),
                    "dsr": deflated_sharpe_from_moments(sc, y, n, 12.0).get("dsr"),
                    "haircut": bonferroni_haircut(sc, y, n, 12.0)["haircut"],
                    "adj": bonferroni_haircut(sc, y, n, 12.0)["sharpe_adj"],
                    "infl": infl,
                    "need": None if not np.isfinite(nd) else nd,
                    "corrected": sc, "verdict": None, "reasons": [],
                })
    return out


HEAD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Can this track record be known to work?</title>
<style>
.viz-root{
  color-scheme:light;
  --surface-1:#ffffff; --plane:#f9f9f9;
  --text-primary:#191919; --text-secondary:#666666;
  --grid:#e7e7e7;
  --series-1:#257de0; --series-2:#f47230; --series-3:#00b894;
  --good:#0aac23; --warning:#fbb315; --critical:#dc3c3d;
}
@media (prefers-color-scheme:dark){ :root:where(:not([data-theme="light"])) .viz-root{
  color-scheme:dark;
  --surface-1:#191919; --plane:#0b0b0b;
  --text-primary:#efefef; --text-secondary:#9c9c9c;
  --grid:#303030;
  --series-1:#338ced; --series-2:#e76624; --series-3:#00a888;
  --good:#12b934;
}}
*{box-sizing:border-box}
body{margin:0;background:var(--plane);color:var(--text-primary);
  font:14px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.viz-root{max-width:1120px;margin:0 auto;padding:28px 20px 64px}
h1{font-size:26px;margin:0 0 4px;letter-spacing:-.02em}
h2{font-size:17px;margin:0 0 2px;letter-spacing:-.01em}
.sub{color:var(--text-secondary);font-size:13px;margin:0 0 22px}
.card{background:var(--surface-1);border:1px solid var(--grid);border-radius:10px;
  padding:18px 20px;margin-bottom:16px}
.cardhead{margin-bottom:14px}
.cardhead p{color:var(--text-secondary);font-size:12.5px;margin:4px 0 0;max-width:72ch}
table{border-collapse:collapse;width:100%;font-size:12.5px;font-variant-numeric:tabular-nums}
th{text-align:right;color:var(--text-secondary);font-weight:500;padding:6px 8px;
  border-bottom:1px solid var(--grid);white-space:nowrap}
th:first-child,td:first-child{text-align:left}
td{padding:6px 8px;border-bottom:1px solid var(--grid);text-align:right}
tbody tr:last-child td{border-bottom:none}
tbody tr.sel{background:color-mix(in srgb,var(--series-1) 9%,transparent)}
tbody tr{cursor:pointer}
svg{display:block;width:100%;height:auto;overflow:visible}
.tick{fill:var(--text-secondary);font-size:11px}
.lab{fill:var(--text-primary);font-size:11.5px}
.axis{stroke:var(--grid);stroke-width:1}
.note{color:var(--text-secondary);font-size:12px;margin:12px 0 0;max-width:78ch}
.pill{font-size:11px;padding:2px 8px;border-radius:999px;font-weight:500;white-space:nowrap}
.p-good{background:color-mix(in srgb,var(--good) 15%,transparent);color:var(--good)}
.p-crit{background:color-mix(in srgb,var(--critical) 14%,transparent);color:var(--critical)}
.p-warn{background:color-mix(in srgb,var(--warning) 22%,transparent);color:var(--text-primary)}
.grid2{display:grid;grid-template-columns:320px 1fr;gap:16px;align-items:start}
@media (max-width:860px){.grid2{grid-template-columns:1fr}}
.fld{margin-bottom:13px}
.fld label{display:block;font-size:11.5px;color:var(--text-secondary);
  text-transform:uppercase;letter-spacing:.05em;margin-bottom:4px}
.fld input,.fld select{width:100%;padding:7px 9px;border-radius:7px;
  border:1px solid var(--grid);background:var(--plane);color:var(--text-primary);
  font:inherit;font-variant-numeric:tabular-nums}
.fld .hint{font-size:11.5px;color:var(--text-secondary);margin-top:3px}
.verdict{border-radius:10px;padding:16px 18px;margin-bottom:14px;
  border:1px solid var(--grid);border-left-width:3px}
.v-good{border-left-color:var(--good)}
.v-bad{border-left-color:var(--warning)}
.v-crit{border-left-color:var(--critical)}
.verdict .vv{font-size:23px;font-weight:600;letter-spacing:-.02em}
.verdict ul{margin:10px 0 0;padding-left:18px;font-size:12.5px;
  color:var(--text-secondary)}
.verdict li{margin:3px 0}
.nums{display:grid;grid-template-columns:repeat(auto-fit,minmax(142px,1fr));gap:10px}
.num{border:1px solid var(--grid);border-radius:9px;padding:11px 13px}
.num .v{font-size:21px;font-weight:600;letter-spacing:-.02em;
  font-variant-numeric:tabular-nums}
.num .l{color:var(--text-secondary);font-size:11px;margin-top:4px;
  text-transform:uppercase;letter-spacing:.04em}
.badge{position:fixed;left:12px;bottom:12px;font-size:11px;padding:5px 10px;
  opacity:.82;
  border-radius:999px;border:1px solid var(--grid);background:var(--surface-1);
  z-index:20;font-variant-numeric:tabular-nums}
code{font:12px ui-monospace,SFMono-Regular,Menlo,monospace;
  background:var(--plane);padding:1px 4px;border-radius:4px}
details{margin-top:12px}
summary{cursor:pointer;color:var(--text-secondary);font-size:12px}
</style></head>
<body><div class="viz-root">
<h1>Can this track record be <i>known</i> to work?</h1>
<p class="sub">A proof of concept &middot; arithmetic on sample size, not an opinion about the strategy</p>
"""


def build() -> Path:
    vec = vectors()
    body = HEAD + """
<div class="card">
  <div class="cardhead"><h2>The question this answers</h2>
  <p>Not &ldquo;does this strategy work.&rdquo; That question usually has no answer
  &mdash; we spent thirty-two tests of our own establishing it. This asks whether the
  evidence on offer <i>could settle the question at all</i>, which always has an
  answer, is cheap to compute, and almost nobody asks first. Every input is something
  a manager can put in an email, and giving them honestly makes the answer
  <i>better</i> for them. The one that does damage is the number of variants tried
  &mdash; and a manager who will not say has answered a different question.</p></div>
</div>

<div class="grid2">
  <div class="card">
    <div class="cardhead"><h2>The three numbers</h2></div>
    <div class="fld"><label for="f-name">Name</label>
      <input id="f-name" type="text" value="Fund X"></div>
    <div class="fld"><label for="f-years">Years of track record</label>
      <input id="f-years" type="number" value="3" min="0.1" step="0.5"></div>
    <div class="fld"><label for="f-sharpe">Claimed annual Sharpe</label>
      <input id="f-sharpe" type="number" value="1.2" step="0.1"></div>
    <div class="fld"><label for="f-trials">Variants tried</label>
      <input id="f-trials" type="number" value="50" min="1" step="1">
      <div class="hint">How many versions existed before this one reached you.</div></div>
    <details><summary>If you also have the monthly returns</summary>
      <div class="fld" style="margin-top:11px"><label for="f-freq">Reporting frequency</label>
        <select id="f-freq">
          <option value="12">monthly</option><option value="252">daily</option>
          <option value="52">weekly</option><option value="4">quarterly</option>
        </select></div>
      <div class="fld"><label for="f-ac">Lag-1 autocorrelation</label>
        <input id="f-ac" type="number" value="0" step="0.05" min="-0.95" max="0.95">
        <div class="hint">Catches smoothed or stale marks.</div></div>
      <div class="fld"><label for="f-skew">Skew</label>
        <input id="f-skew" type="number" value="0" step="0.1"></div>
      <div class="fld"><label for="f-ku">Kurtosis (3 = normal)</label>
        <input id="f-ku" type="number" value="3" step="0.5" min="1"></div>
    </details>
  </div>

  <div>
    <div id="verdict" class="verdict"></div>
    <div class="card">
      <div class="cardhead"><h2>Where the evidence crosses the bar</h2>
      <p>The curve is the smallest annual Sharpe a record of that length could
      distinguish from luck, at 80% power, two-sided, after pricing in the variants
      tried. Above it, a claim is knowable; below it, no amount of conviction helps.
      Your claim is the horizontal line.</p></div>
      <svg id="chart" viewBox="0 0 760 330" role="img"
        aria-label="Detection floor against years of history"></svg>
      <div id="numbers" class="nums" style="margin-top:14px"></div>
    </div>
  </div>
</div>

<div class="card">
  <div class="cardhead"><h2>Worked examples</h2>
  <p>Click any row to load it. Four are illustrative archetypes; three are real
  numbers measured in this repository, including the error we made ourselves &mdash;
  a tool that cannot catch its author's worst mistake is not a product.</p></div>
  <table><thead><tr><th>Track record</th><th>Claim</th><th>Floor</th>
    <th>Needs</th><th>Has</th><th>Verdict</th></tr></thead>
    <tbody id="demo"></tbody></table>
</div>

<div class="card">
  <div class="cardhead"><h2>Calibration: records whose answer is already settled</h2>
  <p>A tool that only scores hypotheticals proves nothing. These five are the
  <i>published</i> factor returns of the two momentum literatures, split at each
  paper's publication date &mdash; a date fixed before anyone looked at the series.
  The field already agrees about the first four. This has to agree too, and it is
  the only part of this page that could have embarrassed us.</p></div>
  <table><thead><tr><th>Track record</th><th>Claim</th><th>Floor</th>
    <th>Needs</th><th>Has</th><th>Verdict</th></tr></thead>
    <tbody id="calib"></tbody></table>
  <p class="note"><b>Read it in pairs.</b> Jegadeesh &amp; Titman's momentum over
  1927&ndash;1992 and Moskowitz&ndash;Ooi&ndash;Pedersen's time-series momentum over
  1985&ndash;2011 are the samples those papers were written on: the tool passes both,
  as thirty years of replication say it should. The same two factors <i>after</i>
  publication are a known puzzle in the literature &mdash; still positive, no longer
  confirmable &mdash; and the tool returns exactly that, on 33.8 and 14.4 years of
  data it did not generate. 99.8 years and 41.4 years respectively, before any
  transaction cost.</p>
  <p class="note">The fifth row is this repository's own re-implementation, run on
  Ken French's 48 industry portfolios. Raw, it scores <b>+0.494</b> against UMD's
  <b>+0.533</b> over the same era &mdash; two implementations, two portfolio sets,
  0.04 of Sharpe apart, which is the evidence that the code measures the thing.
  Charged for the three specifications actually tried, and de-smoothed for the
  <b>+0.143</b> autocorrelation that industry baskets carry, it comes out
  <b>short of its own floor by 0.015</b>. We report it that way rather than charging
  for one specification, which would have passed. See FINDINGS &sect;21.</p>
</div>

<div class="card">
  <div class="cardhead"><h2>What it caught in our own work</h2>
  <p>The argument for this is not that we are careful. It is that the method was
  pointed at its authors first, and these are what it found &mdash; before anyone
  outside had been told otherwise.</p></div>
  <table><thead><tr><th>What we believed</th><th>What the method returned</th></tr></thead>
  <tbody>
    <tr><td style="text-align:left">A market-making result worth building a business on</td>
      <td style="text-align:left">Implied annual Sharpe <b>184&ndash;322</b>, against
      roughly 50 for Virtu at its peak. Dollar-weighting then reversed the sign of the
      per-fill edge outright: 0 of 22 days positive, negative even at a zero fee.
      <b>Retracted.</b> It is the last row of the table above.</td></tr>
    <tr><td style="text-align:left">Our Sharpe ratios were correct</td>
      <td style="text-align:left">A constant 4.3% cash rate had been subtracted across
      a window whose realised rate was <b>1.675%</b>. Every excess-return Sharpe read
      about <b>half</b> its true size, and the years-to-confirm figures four times too
      long.</td></tr>
    <tr><td style="text-align:left">A published slide showing <b>+133%</b></td>
      <td style="text-align:left">It was a loss. Capital moved from a terminated agent
      to the survivors was counted on both sides of the ledger. A deposit is not a
      gain.</td></tr>
    <tr><td style="text-align:left">Our drawdown limit worked</td>
      <td style="text-align:left">A deposit re-pegged the high-water mark, resetting the
      agent's drawdown to zero and handing it a fresh 35% of runway. Two losing agents
      stayed employed <b>two and a half extra years</b>.</td></tr>
    <tr><td style="text-align:left">Our own validation of the signals passed</td>
      <td style="text-align:left">It had been graded on the <i>raw</i> Sharpe rather than
      the de-smoothed one &mdash; a weaker standard than this page applies to a
      stranger. Re-run properly it is <b>marginal, not a pass</b>. That is the fifth row
      of the table above and the most uncomfortable of these five.</td></tr>
  </tbody></table>
  <p class="note">Two of these were the arithmetic on this page returning a verdict.
  Three were found by the test suite built around it. Neither kind is a claim that
  the tool catches everything &mdash; §15 of FINDINGS records two
  conclusion-breaking errors that survived until someone adversarial looked.</p>
</div>

<div class="card">
  <div class="cardhead"><h2>What the numbers mean</h2></div>
  <table><tbody>
    <tr><td><b>Selection benchmark</b></td><td style="text-align:left">
      The Sharpe you expect from the <i>best</i> of N worthless variants. The bar is
      this, not zero. A t-statistic does not know how many siblings it beat to reach
      your desk.</td></tr>
    <tr><td><b>Detection floor</b></td><td style="text-align:left">
      The smallest edge this record could have told apart from luck. A claim below
      its own floor is not refuted &mdash; it is <i>unaddressed</i>, which is worse,
      because the track record cannot speak to it either way.</td></tr>
    <tr><td><b>Deflated Sharpe</b></td><td style="text-align:left">
      Bailey &amp; L&oacute;pez de Prado (2014): the probability the true Sharpe beats
      the selection benchmark, given the length, the search and the shape of the
      returns.</td></tr>
    <tr><td><b>Haircut</b></td><td style="text-align:left">
      Harvey &amp; Liu (2015): how much of the claim survives knowing how many
      attempts produced it. Sixty to seventy percent is ordinary.</td></tr>
    <tr><td><b>De-smoothing</b></td><td style="text-align:left">
      Lo (2002): annualising by &radic;12 assumes independent months. Stale marks
      break that in the manager's favour. A lag-1 of 0.3 inflates a reported Sharpe
      by about 32%.</td></tr>
  </tbody></table>
  <p class="note">Limits, stated plainly: this prices sample length, search intensity,
  return shape and smoothing. It does <b>not</b> see leverage, liquidity, counterparty
  risk, fraud, or a regime that has ended. A PASS means the claim is <i>answerable
  and answered</i> on its own numbers &mdash; not that the money is safe.</p>
</div>

<div class="badge" id="badge">checking&hellip;</div>
<script>
const VEC = __VEC__, TOL = __TOL__, REF = __REF__;
</script>
<script>
/* ---- normal distribution -------------------------------------------------
   Acklam's quantile (|rel err| < 1.15e-9) and a Chebyshev erfc. The page
   checks itself against Python's scipy below; tolerance is __TOL__. */
function ncdf(x){ return 0.5*erfc(-x/Math.SQRT2); }
function erfc(x){
  // Numerical Recipes erfccheb. The Chebyshev argument is ty = 4t - 2; using
  // t - 0.5 here silently biases every probability on the page, which is what
  // the self-check below caught the first time this was built.
  const z=Math.abs(x), t=2/(2+z), y=4*t-2;
  const c=[-1.3026537197817094,6.4196979235649026e-1,1.9476473204185836e-2,
   -9.561514786808631e-3,-9.46595344482036e-4,3.66839497852761e-4,
   4.2523324806907e-5,-2.0278578112534e-5,-1.624290004647e-6,1.303655835580e-6,
   1.5626441722e-8,-8.5238095915e-8,6.529054439e-9,5.059343495e-9,
   -9.91364156e-10,-2.27365122e-10,9.6467911e-11,2.394038e-12,-6.886027e-12,
   8.94487e-13,3.13092e-13,-1.12708e-13,3.81e-16,7.106e-15];
  let d=0,dd=0,tmp;
  for(let j=c.length-1;j>0;j--){ tmp=d; d=y*d-dd+c[j]; dd=tmp; }
  const ans=t*Math.exp(-z*z+0.5*(c[0]+y*d)-dd);
  return x>=0?ans:2-ans;
}
function nppf(p){
  if(p<=0) return -Infinity; if(p>=1) return Infinity;
  const a=[-3.969683028665376e+01,2.209460984245205e+02,-2.759285104469687e+02,
   1.383577518672690e+02,-3.066479806614716e+01,2.506628277459239e+00],
   b=[-5.447609879822406e+01,1.615858368580409e+02,-1.556989798598866e+02,
   6.680131188771972e+01,-1.328068155288572e+01],
   c=[-7.784894002430293e-03,-3.223964580411365e-01,-2.400758277161838e+00,
   -2.549732539343734e+00,4.374664141464968e+00,2.938163982698783e+00],
   d=[7.784695709041462e-03,3.224671290700398e-01,2.445134137142996e+00,
   3.754408661907416e+00];
  const pl=0.02425; let q,r,x;
  if(p<pl){ q=Math.sqrt(-2*Math.log(p));
    x=(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/
      ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1); }
  else if(p<=1-pl){ q=p-0.5; r=q*q;
    x=(((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q/
      (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1); }
  else { q=Math.sqrt(-2*Math.log(1-p));
    x=-(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/
      ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1); }
  // one Halley step against the Chebyshev erfc, to land inside tolerance
  const e=0.5*erfc(-x/Math.SQRT2)-p, u=e*Math.sqrt(2*Math.PI)*Math.exp(x*x/2);
  return x-u/(1+x*u/2);
}

/* ---- the model, mirroring signal_or_noise/verify.py ---------------------------- */
const EULER=0.5772156649015329;
function expectedMaxSharpe(n,v){
  if(n<2||!isFinite(v)||v<=0) return 0;
  const q1=nppf(1-1/n), q2=nppf(1-1/(n*Math.E));
  return Math.sqrt(v)*((1-EULER)*q1+EULER*q2);
}
function selectionBenchmark(n,nobs,ppy){
  if(nobs<2) return NaN;
  return expectedMaxSharpe(n,1/nobs)*Math.sqrt(ppy);
}
function zcrit(alpha,two){ return nppf(1-(two?alpha/2:alpha)); }
function mde(years,n,ppy,power,alpha,two){
  const N=years*ppy; if(N<2) return NaN;
  const sr0=expectedMaxSharpe(n,1/N);
  return (sr0+(zcrit(alpha,two)+nppf(power))/Math.sqrt(N-1))*Math.sqrt(ppy);
}
function yearsToConfirm(s,n,ppy,power,alpha,two){
  if(!(s>0)) return Infinity;
  const short=y=>!(mde(y,n,ppy,power,alpha,two)<=s);
  let lo=2.5/ppy, hi=1e4;
  if(short(hi)) return Infinity;
  if(!short(lo)) return lo;
  for(let i=0;i<200;i++){ const m=Math.sqrt(lo*hi); if(short(m)) lo=m; else hi=m; }
  return hi;
}
function dsrFromMoments(s,years,n,ppy,skew,kurt){
  const N=years*ppy;
  if(N<20) return {dsr:NaN,reason:"fewer than 20 observations"};
  const sp=s/Math.sqrt(ppy), sr0=expectedMaxSharpe(n,1/N);
  const den=1-skew*sp+((kurt-1)/4)*sp*sp;
  if(den<=0) return {dsr:NaN,reason:"degenerate higher moments"};
  const z=(sp-sr0)*Math.sqrt(N-1)/Math.sqrt(den);
  return {dsr:ncdf(z),z:z,sr0:sr0*Math.sqrt(ppy),
          assumed_normal:skew===0&&kurt===3};
}
function haircut(s,years,n,ppy){
  const N=years*ppy, t=s/Math.sqrt(ppy)*Math.sqrt(N);
  if(!(t>0)) return {sharpe_adj:0,haircut:1,t:t,t_adj:0};
  const p=2*(1-ncdf(t)), pa=Math.min(1,p*Math.max(1,n));
  const ta=pa>=1?0:nppf(1-pa/2);
  return {sharpe_adj:s*ta/t,haircut:1-(s*ta/t)/s,t:t,t_adj:ta,p:p,p_adj:pa};
}
function inflation(rho,ppy){
  const q=Math.round(ppy); if(q<2) return {inflation:1,autocorr:rho};
  let sum=0; for(let k=1;k<q;k++) sum+=(q-k)*Math.pow(rho,k);
  const vr=q+2*sum;
  return vr<=0?{inflation:NaN,autocorr:rho}:{inflation:Math.sqrt(vr/q),autocorr:rho};
}
function assess(r,power,alpha){
  power=power||0.80; alpha=alpha||0.05;
  const sm=inflation(r.autocorr,r.ppy);
  const s=(isFinite(sm.inflation)&&sm.inflation>0)?r.sharpe/sm.inflation:r.sharpe;
  const nobs=r.years*r.ppy;
  const floor=mde(r.years,r.trials,r.ppy,power,alpha,true);
  const floor1=mde(r.years,r.trials,r.ppy,power,alpha,false);
  const bench=selectionBenchmark(r.trials,nobs,r.ppy);
  const d=dsrFromMoments(s,r.years,r.trials,r.ppy,r.skew,r.kurtosis);
  const hc=haircut(s,r.years,r.trials,r.ppy);
  const need=yearsToConfirm(s,r.trials,r.ppy,power,alpha,true);
  const reasons=[];
  if(sm.inflation>1.05) reasons.push(
    `lag-1 autocorrelation of ${r.autocorr.toFixed(2)} inflates the reported Sharpe `+
    `by ${((sm.inflation-1)*100).toFixed(0)}%; ${r.sharpe.toFixed(2)} is really ${s.toFixed(2)}`);
  if(s<bench) reasons.push(
    `below the selection benchmark: the best of ${r.trials.toLocaleString()} null `+
    `variants would be expected to score ${bench.toFixed(2)}`);
  if(s<floor) reasons.push(
    `below its own detection floor of ${floor.toFixed(2)} at 80% power \u2014 this `+
    `record could not have distinguished the claim from luck`);
  if(isFinite(need)&&need>r.years) reasons.push(
    `needs ${need.toFixed(1)} years at the claimed size; has ${r.years.toFixed(1)}`);
  if(isFinite(d.dsr)&&d.dsr<0.95) reasons.push(
    `deflated Sharpe ${d.dsr.toFixed(3)}, below 0.95`);
  if(hc.haircut>0.5) reasons.push(
    `${(hc.haircut*100).toFixed(0)}% of the claim is haircut by the search: `+
    `${s.toFixed(2)} becomes ${hc.sharpe_adj.toFixed(2)}`);
  const maxref=Math.max.apply(null,Object.values(REF));
  let verdict;
  if(s>maxref){ verdict="IMPLAUSIBLE"; reasons.unshift(
      `a Sharpe of ${s.toFixed(2)} exceeds every reference point we have, `+
      `including market making at its peak`); }
  else if(!isFinite(d.dsr)) verdict="INSUFFICIENT DATA";
  else if(s<floor) verdict="NOT ESTABLISHED";
  else if(d.dsr>=0.95) verdict="ESTABLISHED";
  else verdict="NOT ESTABLISHED";
  if(verdict==="ESTABLISHED"&&!reasons.length) reasons.push(
    `clears the ${bench.toFixed(2)} selection benchmark and the ${floor.toFixed(2)} `+
    `detection floor, with deflated Sharpe ${d.dsr.toFixed(3)}`);
  return {mde:floor,mde1:floor1,bench:bench,dsr:d,haircut:hc,smoothing:sm,
          need:need,corrected:s,verdict:verdict,reasons:reasons};
}

/* ---- self-check against Python ------------------------------------------ */
(function(){
  let worst=0, bad=0, n=0;
  const cmp=(a,b)=>{ if(a===null||b===null||!isFinite(a)||!isFinite(b)) return;
    n++; const d=Math.abs(a-b)/Math.max(1,Math.abs(b)); if(d>worst) worst=d;
    if(d>TOL) bad++; };
  VEC.forEach(v=>{
    const a=assess({years:v.years,sharpe:v.sharpe,trials:v.trials,ppy:v.ppy,
      autocorr:v.autocorr,skew:v.skew,kurtosis:v.kurtosis});
    cmp(a.mde,v.mde); cmp(a.mde1,v.mde1); cmp(a.bench,v.bench);
    cmp(a.dsr.dsr,v.dsr); cmp(a.haircut.haircut,v.haircut);
    cmp(a.haircut.sharpe_adj,v.adj); cmp(a.smoothing.inflation,v.infl);
    cmp(a.corrected,v.corrected);
    cmp(isFinite(a.need)?a.need:null, v.need);
    if(v.verdict){ n++; if(a.verdict!==v.verdict) bad++; }
  });
  const b=document.getElementById('badge');
  if(bad===0){ b.className='badge'; b.style.color='var(--good)';
    b.textContent=`\u2713 agrees with Python: ${n} checks on ${VEC.length} cases, `+
      `max rel. diff ${worst.toExponential(1)}`; }
  else { b.style.color='var(--critical)';
    b.textContent=`\u2717 DISAGREES with Python on ${bad} of ${n} checks`; }
})();

/* ---- UI ------------------------------------------------------------------ */
const $=s=>document.querySelector(s);
const F={name:$('#f-name'),years:$('#f-years'),sharpe:$('#f-sharpe'),
  trials:$('#f-trials'),freq:$('#f-freq'),ac:$('#f-ac'),skew:$('#f-skew'),
  ku:$('#f-ku')};
function read(){
  return {name:F.name.value||'Unnamed',
    years:Math.max(0.1,+F.years.value||0.1), sharpe:+F.sharpe.value||0,
    trials:Math.max(1,Math.round(+F.trials.value||1)), ppy:+F.freq.value,
    autocorr:Math.min(0.95,Math.max(-0.95,+F.ac.value||0)),
    skew:+F.skew.value||0, kurtosis:Math.max(1,+F.ku.value||3)};
}
const mk=(t,a)=>{const e=document.createElementNS('http://www.w3.org/2000/svg',t);
  for(const k in a) e.setAttribute(k,a[k]); return e;};

function draw(r,a){
  const svg=$('#chart'); svg.textContent='';
  const W=760,H=330,mL=52,mR=96,mT=18,mB=38, pw=W-mL-mR, ph=H-mT-mB;
  const xmax=Math.max(26,r.years*1.5);
  const ymax=Math.max(3, a.corrected*1.35, Math.min(a.mde*1.15,
    mde(0.6,r.trials,r.ppy,0.8,0.05,true)||3));
  const X=v=>mL+Math.min(v,xmax)/xmax*pw, Y=v=>mT+ph-Math.min(v,ymax)/ymax*ph;
  for(let g=0;g<=5;g++){ const v=ymax*g/5;
    svg.appendChild(mk('line',{x1:mL,x2:mL+pw,y1:Y(v),y2:Y(v),class:'axis'}));
    const t=mk('text',{x:mL-8,y:Y(v)+4,class:'tick','text-anchor':'end'});
    t.textContent=v.toFixed(1); svg.appendChild(t); }
  const step=xmax>30?10:5;
  for(let v=0;v<=xmax;v+=step){ const t=mk('text',{x:X(v),y:H-14,class:'tick','text-anchor':'middle'});
    t.textContent=v+(v===0?'':' yr'); svg.appendChild(t); }
  const yl=mk('text',{x:mL-8,y:mT-4,class:'tick','text-anchor':'end'});
  yl.textContent='Sharpe'; svg.appendChild(yl);

  // the floor curve
  let dd='', first=true;
  for(let i=0;i<=240;i++){
    const yv=0.25+(xmax-0.25)*i/240, f=mde(yv,r.trials,r.ppy,0.8,0.05,true);
    if(!isFinite(f)||f>ymax*1.5) continue;
    dd+=(first?'M':'L')+X(yv).toFixed(1)+' '+Y(f).toFixed(1); first=false;
  }
  svg.appendChild(mk('path',{d:dd,fill:'none',stroke:'var(--series-2)','stroke-width':2}));
  const fl=mk('text',{x:mL+pw+6,y:Y(mde(xmax,r.trials,r.ppy,0.8,0.05,true))+4,class:'lab',
    fill:'var(--series-2)'});
  fl.textContent='detection floor'; svg.appendChild(fl);

  // the claim
  svg.appendChild(mk('line',{x1:mL,x2:mL+pw,y1:Y(a.corrected),y2:Y(a.corrected),
    stroke:'var(--series-1)','stroke-width':2,'stroke-dasharray':'5 4'}));
  const cl=mk('text',{x:mL+pw+6,y:Y(a.corrected)+4,class:'lab',fill:'var(--series-1)'});
  cl.textContent='claim '+a.corrected.toFixed(2); svg.appendChild(cl);

  // where you are, and where you would cross
  svg.appendChild(mk('line',{x1:X(r.years),x2:X(r.years),y1:mT,y2:mT+ph,
    stroke:'var(--text-secondary)','stroke-width':1,'stroke-dasharray':'3 3'}));
  const hl=mk('text',{x:X(r.years),y:mT-4,class:'tick','text-anchor':'middle'});
  hl.textContent='has '+r.years.toFixed(1)+' yr'; svg.appendChild(hl);
  svg.appendChild(mk('circle',{cx:X(r.years),cy:Y(a.corrected),r:5,
    fill:'var(--series-1)',stroke:'var(--surface-1)','stroke-width':2}));

  if(isFinite(a.need)&&a.need<=xmax){
    svg.appendChild(mk('circle',{cx:X(a.need),cy:Y(a.corrected),r:4.5,
      fill:'var(--good)',stroke:'var(--surface-1)','stroke-width':2}));
    const nl=mk('text',{x:X(a.need),y:Y(a.corrected)-12,class:'lab',
      fill:'var(--good)','text-anchor':'middle'});
    nl.textContent='knowable at '+a.need.toFixed(1)+' yr'; svg.appendChild(nl);
  } else if(isFinite(a.need)){
    const nl=mk('text',{x:mL+pw/2,y:mT+14,class:'lab',fill:'var(--text-secondary)',
      'text-anchor':'middle'});
    nl.textContent='knowable at '+a.need.toFixed(0)+' years \u2014 off this axis';
    svg.appendChild(nl);
  }
}

function render(){
  const r=read(), a=assess(r);
  const v=$('#verdict');
  v.className='verdict '+(a.verdict==='ESTABLISHED'?'v-good':
    a.verdict==='IMPLAUSIBLE'?'v-crit':'v-bad');
  v.innerHTML='<div class="vv">'+a.verdict+'</div><ul>'+
    a.reasons.map(x=>'<li>'+x+'</li>').join('')+'</ul>';
  const need=isFinite(a.need)?(a.need<0.1?'&lt;0.1':a.need.toFixed(1)):'never';
  const cells=[
    [a.mde.toFixed(2),'detection floor'],
    [a.bench.toFixed(2),'selection benchmark'],
    [isFinite(a.dsr.dsr)?a.dsr.dsr.toFixed(3):'n/a','deflated sharpe'],
    [(a.haircut.haircut*100).toFixed(0)+'%','haircut'],
    [need,'years needed'],
    [a.corrected.toFixed(2),'sharpe used'],
  ];
  $('#numbers').innerHTML=cells.map(c=>
    '<div class="num"><div class="v">'+c[0]+'</div><div class="l">'+c[1]+'</div></div>'
  ).join('');
  draw(r,a);
  document.querySelectorAll('#demo tr, #calib tr').forEach(t=>t.classList.remove('sel'));
}
Object.values(F).forEach(e=>{e.addEventListener('input',render);
  e.addEventListener('change',render);});

VEC.filter(v=>v.tag!=='grid').forEach((v,i)=>{
  const tb=$(v.tag==='known answer'?'#calib':'#demo');
  const a=assess({years:v.years,sharpe:v.sharpe,trials:v.trials,ppy:v.ppy,
    autocorr:v.autocorr,skew:v.skew,kurtosis:v.kurtosis});
  const pill=a.verdict==='ESTABLISHED'?'p-good':
    a.verdict==='IMPLAUSIBLE'?'p-crit':'p-warn';
  const lbl=a.verdict==='ESTABLISHED'?'PASS':
    a.verdict==='IMPLAUSIBLE'?'IMPLAUSIBLE':'INSUFFICIENT';
  const need=isFinite(a.need)?(a.need<0.1?'&lt;0.1 yr':a.need.toFixed(1)+' yr'):'never';
  const tr=document.createElement('tr');
  tr.innerHTML='<td>'+v.name+' <span style="color:var(--text-secondary)">&middot; '+
    v.tag+'</span></td><td>'+v.sharpe.toFixed(2)+'</td><td>'+a.mde.toFixed(2)+
    '</td><td>'+need+'</td><td>'+v.years.toFixed(1)+' yr</td>'+
    '<td><span class="pill '+pill+'">'+lbl+'</span></td>';
  tr.addEventListener('click',()=>{
    F.name.value=v.name; F.years.value=v.years; F.sharpe.value=v.sharpe;
    F.trials.value=v.trials; F.freq.value=String(v.ppy); F.ac.value=v.autocorr;
    F.skew.value=v.skew; F.ku.value=v.kurtosis;
    render(); tr.classList.add('sel');
    document.querySelector('#verdict').scrollIntoView({behavior:'smooth',block:'center'});
  });
  tb.appendChild(tr);
});
render();
</script>
</div></body></html>
"""
    body = (body.replace("__VEC__", json.dumps(vec))
                .replace("__TOL__", repr(TOL))
                .replace("__REF__", json.dumps(REFERENCE)))
    out = ROOT / "docs" / "poc.html"
    out.write_text(body)
    return out


def main() -> int:
    p = build()
    print(f"wrote {p}  ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
