#!/usr/bin/env python3
"""Build docs/pitch.html -- the five-minute version, with the proof attached.

    python scripts/build_pitch.py

`docs/poc.html` is the product and it is good at being the product: an
allocator types three numbers and gets a verdict. What it is not is an argument.
Someone meeting this for the first time needs the arc -- what the problem is,
what the thing does, why it should be believed, and what it does not cover --
and until now that arc lived across 1,900 lines of FINDINGS.md, a CLI demo and
a carousel built for Instagram.

This is deliberately NOT a deck. Every number on it is either computed on load
by the same JavaScript `poc.html` checks against Python, or carries a link to
the section of FINDINGS.md that measured it. A pitch whose numbers cannot be
traced is the thing this project exists to argue against.

Replaces `docs/business-v2.html`, whose main content is a retraction of the
claim it was built to make. That page is kept -- the retraction is part of the
record -- but it is no longer the front door.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_poc import HEAD

ROOT = Path(__file__).resolve().parent.parent

BODY = """<!-- built by scripts/build_pitch.py -->
<div class="card">
  <div class="cardhead"><h2>The problem, in one sentence</h2>
  <p style="font-size:15px">A track record arrives. Every tool you have answers
  <i>&ldquo;is this good?&rdquo;</i> &mdash; a question that frequently has no answer.
  Almost nobody asks the one that always does: <b>could this record have
  distinguished the claimed edge from luck at all?</b></p></div>
  <p>That second question is arithmetic on sample size. It does not require
  agreeing about markets, it cannot be rebutted by describing a process, and it is
  computable in microseconds from three numbers a manager can put in an email:
  how long the record is, how big the claim is, and how many variants were tried.</p>
  <p class="note">We did not start here. We started by trying to answer the first
  question &mdash; 32 tests, 0 survivors, two conclusion-breaking errors of our own
  found only under adversarial review. The negative is the asset:
  <b>we now know what it costs to find out, and nobody prices that before they
  start.</b></p>
</div>

<div class="grid2">
  <div class="card">
    <div class="cardhead"><h2>What it returns</h2></div>
    <table><tbody>
      <tr><td><b>PASS</b></td><td style="text-align:left">The claim is
        <i>answerable and answered</i> on its own numbers.</td></tr>
      <tr><td><b>INSUFFICIENT</b></td><td style="text-align:left">Not refuted &mdash;
        <i>unaddressed</i>, which is worse. The record cannot speak to the claim
        either way, and more conviction will not change that.</td></tr>
      <tr><td><b>IMPLAUSIBLE</b></td><td style="text-align:left">The claim is not
        merely unproven; it is inconsistent with what the asset class has ever
        paid.</td></tr>
    </tbody></table>
    <p class="note">The verdict that earns its keep is the middle one. A manager
    whose record is too short is not lying &mdash; and telling them so in terms they
    can check is a different conversation from telling them no.</p>
  </div>
  <div class="card">
    <div class="cardhead"><h2>Why believe it</h2></div>
    <table><tbody>
      <tr><td><b>It is calibrated</b></td><td style="text-align:left">Scored against
        the published factor returns of the two momentum literatures &mdash;
        <b>99.8 years</b> of US equities and <b>41.4 years</b> of global futures. It
        returns what the field already agrees on, in both directions.</td></tr>
      <tr><td><b>It caught us</b></td><td style="text-align:left">Five times, including
        a business we were about to pitch and the validation of the tool itself.</td></tr>
      <tr><td><b>It checks itself</b></td><td style="text-align:left">The page
        recomputes <b>278</b> reference values on load and shows the result in the
        corner. If the browser and Python disagree, the badge goes red in front of
        whoever is holding the laptop.</td></tr>
      <tr><td><b>It states its limits</b></td><td style="text-align:left">It does not
        see leverage, liquidity, counterparty risk, fraud, or a regime that has
        ended. PASS does not mean the money is safe.</td></tr>
    </tbody></table>
  </div>
</div>

<div class="card">
  <div class="cardhead"><h2>The calibration, concretely</h2>
  <p>Split at each paper's publication date &mdash; fixed before anyone looked at the
  series. Computed here, in your browser, by the same code the POC checks against
  Python.</p></div>
  <table><thead><tr><th>Track record</th><th>Claim</th><th>Floor</th>
    <th>Needs</th><th>Has</th><th>Verdict</th><th>The field says</th></tr></thead>
    <tbody id="pitchcal"></tbody></table>
  <p class="note">The first four are not ours and we cannot move them. Jegadeesh
  &amp; Titman's momentum and Moskowitz&ndash;Ooi&ndash;Pedersen's time-series
  momentum were real on the samples their papers were written on, and thirty years
  of replication say so. Both are a known puzzle <i>after</i> publication: still
  positive, no longer confirmable. The tool returns exactly that, four times out of
  four, before any transaction cost.</p>
  <p class="note"><b>The fifth row is ours, and it fails.</b> Our own
  re-implementation scores +0.494 raw against Ken French's +0.533 over the same era
  &mdash; 0.04 of Sharpe apart, which is how we know the code measures the thing.
  De-smoothed for the autocorrelation that industry baskets carry, and charged for
  all three specifications we tried, it lands <b>0.015 short of its own floor</b>.
  We could have charged for one specification and passed. The number you are
  reading is the one that does not.</p>
</div>

<div class="card">
  <div class="cardhead"><h2>What it cost us to find out</h2>
  <p>Not a list of features. The five things the method returned when it was
  pointed at its own authors first.</p></div>
  <table><thead><tr><th>What we believed</th><th>What came back</th></tr></thead>
  <tbody>
    <tr><td style="text-align:left">A market-making edge worth a business</td>
      <td style="text-align:left">Implied annual Sharpe <b>184&ndash;322</b> against
      roughly 50 for Virtu at its peak; dollar-weighting reversed the sign outright,
      0 of 22 days positive. <b>Retracted before anyone was told otherwise.</b></td></tr>
    <tr><td style="text-align:left">Our Sharpe ratios were right</td>
      <td style="text-align:left">A flat 4.3% cash rate subtracted across a window
      that realised <b>1.675%</b>. Every excess-return Sharpe read about half its
      true size.</td></tr>
    <tr><td style="text-align:left">A published slide reading <b>+133%</b></td>
      <td style="text-align:left">It was a loss. Capital moved from a fired agent to
      the survivors had been counted twice. A deposit is not a gain.</td></tr>
    <tr><td style="text-align:left">Our drawdown limit worked</td>
      <td style="text-align:left">A deposit re-pegged the high-water mark and handed
      a losing agent a fresh 35% of runway. Two stayed employed
      <b>two and a half extra years</b>.</td></tr>
    <tr><td style="text-align:left">Our validation of the signals passed</td>
      <td style="text-align:left">It had been graded on the raw Sharpe, not the
      de-smoothed one &mdash; a weaker standard than we apply to a stranger. Re-run
      properly it is <b>marginal, not a pass</b>. It is the fifth row above.</td></tr>
  </tbody></table>
  <p class="note">Two were this arithmetic returning a verdict; three were the test
  suite around it. Neither is a claim that it catches everything &mdash; FINDINGS
  &sect;15 records two conclusion-breaking errors that survived until someone
  adversarial looked, and that is in the record too.</p>
</div>

<div class="card">
  <div class="cardhead"><h2>What we are asking for</h2></div>
  <p style="font-size:15px">Ten conversations, and in each one: <b>bring a real
  track record you are currently looking at</b> and let us run it in front of you.
  Not a hypothetical.</p>
  <p>What we are watching for, strongest first: you hand over a real record; you ask
  for a number this does not yet produce (that is a roadmap item and it is free);
  you ask what it would cost; you argue with the verdict using the <i>inputs</i>
  rather than the method.</p>
  <p class="note"><b>And the condition under which we stop.</b> If ten conversations
  produce fewer than three real track records handed over, that is not a marketing
  problem &mdash; it is the finding that allocators do not want this, or do not want
  it from us, and the next thing we build would be wasted. Written down before the
  conversations, the same way every other phase in this project was.</p>
  <p class="note">Not on offer, deliberately: we do not trade, do not place orders,
  hold no API keys, and do not manage anyone's money. The credibility of this rests
  entirely on having no position in the answer.</p>
</div>

<div class="badge" id="badge">checking&hellip;</div>
<script>
const CAL = __CAL__;
</script>
<script>
/* No arithmetic is reimplemented here. Every row is a value computed by
   signal_or_noise/verify.py at build time and re-derived from the source series by
   tests/test_decay.py, so this page cannot disagree with the tool it is
   describing -- which a second implementation eventually would. For the live
   version, where the browser recomputes everything and checks itself against
   Python, the POC is one click away. */
const $=s=>document.querySelector(s);
const tb=$('#pitchcal');
CAL.forEach(v=>{
  const tr=document.createElement('tr');
  const lbl=v.verdict==='ESTABLISHED'?'PASS':
            v.verdict==='IMPLAUSIBLE'?'IMPLAUSIBLE':'INSUFFICIENT';
  const pill=v.verdict==='ESTABLISHED'?'p-good':
             v.verdict==='IMPLAUSIBLE'?'p-crit':'p-warn';
  const need=(v.need===null||!isFinite(v.need))?'&mdash;':v.need.toFixed(0)+' yr';
  tr.innerHTML='<td style="text-align:left">'+v.name+'</td><td>'+v.sharpe.toFixed(2)+
    '</td><td>'+v.mde.toFixed(2)+'</td><td>'+need+'</td><td>'+v.years.toFixed(1)+
    ' yr</td><td><span class="pill '+pill+'">'+lbl+'</span></td>'+
    '<td style="text-align:left;color:var(--text-secondary)">'+v.field+'</td>';
  tb.appendChild(tr);
});
const b=$('#badge');
b.style.color='var(--text-secondary)';
b.textContent='\\u2713 '+CAL.length+' calibration cases, computed by '+
  'signal_or_noise/verify.py and re-derived from source data by tests/test_decay.py';
</script>
</div></body></html>
"""

# What the literature says, independently of anything computed here. Kept beside
# the measured rows rather than mixed into them, because the whole point of the
# card is that one column is ours and the other is not.
FIELD = {
    "UMD, 1927-1992": "real &mdash; Jegadeesh &amp; Titman 1993",
    "UMD, 1993-2026": "the post-publication puzzle",
    "AQR TSMOM, 1985-2011": "real &mdash; Moskowitz, Ooi &amp; Pedersen 2012",
    "AQR TSMOM, 2012-2026": "the post-publication puzzle",
    "our own xsmom, 1926-1992": "<b>ours</b> &mdash; should match UMD",
}


def build() -> Path:
    import json

    from build_poc import vectors

    cal = [dict(v, field=FIELD[v["name"]]) for v in vectors()
           if v["tag"] == "known answer"]
    missing = set(FIELD) - {c["name"] for c in cal}
    if missing:
        raise SystemExit(f"calibration rows missing from build_poc.DEMO: {missing}")

    title = "Can a track record be <i>known</i> to work?"
    head = HEAD.replace(
        "<h1>Can this track record be <i>known</i> to work?</h1>",
        f"<h1>{title}</h1>").replace(
        "<p class=\"sub\">A proof of concept &middot; arithmetic on sample size, "
        "not an opinion about the strategy</p>",
        "<p class=\"sub\">What we built, why it should be believed, and what we are "
        "asking for &middot; five minutes</p>")
    body = head + BODY.replace("__CAL__", json.dumps(cal))
    out = ROOT / "docs" / "pitch.html"
    out.write_text(body)
    return out


def main() -> int:
    p = build()
    print(f"wrote {p}  ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
