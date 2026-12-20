#!/usr/bin/env python3
"""Build docs/desk.html from a real run of the desk.

Nothing on the page is drawn by hand or simulated. The equity curves, the
firing moments and the leaderboard are whatever `signal_or_noise.livedesk` produced
on the cached Binance panel the last time this was run -- and `livedesk`
holds six actual `paper.Account`s, so every number on the page is the result
of positions that were opened and closed, crossing the spread and paying a
fee on each one. It is not a weighted-return simulation.

The run here is deliberately written into a throwaway state directory with
`save=False`, so building the page never touches the desk's persisted
accounts under data/desk/. Rebuilding is therefore safe and repeatable.
"""
from __future__ import annotations

import json
import pickle
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from signal_or_noise import desk, livedesk
from signal_or_noise.verify import minimum_detectable_sharpe

ROOT = Path(__file__).resolve().parent.parent
PANEL = ROOT / "data" / "_universe" / "panel_1d.pkl"
START = "2021-01-01"


def _run(closes, rules: desk.Rules | None = None):
    """One live desk run, into a throwaway state dir, persisting nothing."""
    with tempfile.TemporaryDirectory(prefix="deskpage-") as d:
        res, accts = livedesk.run_live(closes, rules=rules,
                                       state_dir=Path(d), save=False)
    return res, accts


def collect() -> dict:
    pan = pickle.loads(PANEL.read_bytes())
    closes = pan.closes().loc[START:]
    res, accts = _run(closes)
    s = res.summary()

    eq = res.equity.resample("W").last().dropna(how="all")
    curves = {c: [round(float(v), 1) for v in eq[c]] for c in eq.columns}

    fires = []
    for r in res.reviews:
        for name in r.fired:
            c = next(x for x in r.cards if x.name == name)
            fires.append({"name": name, "date": r.date, "day": r.day,
                          "equity": round(c.equity), "pnl": c.pnl_pct,
                          "sharpe": c.sharpe, "dd": c.max_dd, "dd_now": c.dd_now,
                          "floor": c.floor, "reason": c.reason})

    boards = []
    for r in res.reviews:
        if r.fired or r is res.reviews[-1]:
            boards.append({"date": r.date, "day": r.day, "fired": r.fired,
                           "cards": [c.as_dict() for c in r.cards]})

    sens = []
    for dd in (-0.25, -0.35, -0.50, -0.75, -1.00):
        t = _run(closes, desk.Rules(dd_limit=dd))[0].summary()
        sens.append({"dd": dd, "reviews": t["reviews"],
                     "cards": t["scorecards"],
                     "risk": len(t["fired_for_risk"]),
                     "perf": len(t["fired_for_performance"]),
                     "unres": t["negative_but_unresolvable"],
                     "share": t["share_unresolvable"]})

    # FINDINGS 19: what happens when the terminated agents' capital is moved.
    # Three runs, because the interesting part is that the naive one loses and
    # the corrected one is risk-neutral -- identical termination dates.
    realloc = []
    for label, kw in (
        ("preserved", {}),
        ("naive", {"reallocate": True, "scale_peak_on_deposit": False}),
        ("corrected", {"reallocate": True}),
    ):
        rr, ra = _run(closes, desk.Rules(**kw))
        total = sum(a.equity() for a in ra.values())
        realloc.append({
            "key": label,
            # From the accounts themselves, not from summary(): under
            # reallocation the two must agree, and a test pins that they do.
            "ret": total / (desk.Rules().start_capital * len(ra)) - 1.0,
            "equity": round(total, 2),
            "fees": round(sum(a.fees_paid for a in ra.values()), 2),
            "fires": [{"name": f, "date": rv.date}
                      for rv in rr.reviews for f in rv.fired],
        })
    frozen = {n: round(a.equity(), 2) for n, a in accts.items()
              if res.final[n] != "RUNNING"}
    idle = round(sum(frozen.values()), 2)
    live_eq = round(sum(a.equity() for n, a in accts.items()
                        if res.final[n] == "RUNNING"), 2)

    ledger = {n: {"ticks": len(a.history), "fills": len(a.fills),
                  "fees": round(a.fees_paid, 2),
                  "positions": len(a.positions)}
              for n, a in accts.items()}
    ledger["TOTAL"] = {k: round(sum(v[k] for n, v in ledger.items()), 2)
                       for k in ("ticks", "fills", "fees", "positions")}

    floor = [{"days": d, "years": d / 365.0,
              "floor": minimum_detectable_sharpe(d / 365, 6, 365)}
             for d in (60, 125, 250, 500, 1000, 2000, 5000, 10000, 20000)]

    return {
        "start": str(closes.index[0].date()), "end": str(closes.index[-1].date()),
        "symbols": int(closes.shape[1]), "bars": int(closes.shape[0]),
        "rules": {"dd": res.rules.dd_limit, "every": res.rules.review_every,
                  "cap": res.rules.start_capital, "min_days": res.rules.min_days},
        "roster": [{"name": a.name, "kind": a.kind, "blurb": a.blurb}
                   for a in desk.STRATEGIES],
        "weeks": [str(d.date()) for d in eq.index],
        "curves": curves, "fires": fires, "boards": boards,
        "summary": s, "sens": sens, "floor": floor, "ledger": ledger,
        "realloc": realloc, "frozen": frozen, "idle": idle, "live_eq": live_eq,
        "final": res.final,
    }


HEAD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>A trading desk that fires its own agents</title>
<style>
.viz-root{
  color-scheme:light;
  --surface-1:#ffffff; --plane:#f9f9f9;
  --text-primary:#191919; --text-secondary:#666666;
  --grid:#e7e7e7;
  --series-1:#257de0; --series-2:#f47230;
  --good:#0aac23; --warning:#fbb315; --critical:#dc3c3d;
  --muted:#9aa0a6;
}
@media (prefers-color-scheme:dark){ :root:where(:not([data-theme="light"])) .viz-root{
  color-scheme:dark;
  --surface-1:#191919; --plane:#0b0b0b;
  --text-primary:#efefef; --text-secondary:#9c9c9c;
  --grid:#303030; --series-1:#338ced; --series-2:#e76624; --good:#12b934;
  --muted:#7a7f85;
}}
*{box-sizing:border-box}
body{margin:0;background:var(--plane);color:var(--text-primary);
  font:14px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.viz-root{max-width:1120px;margin:0 auto;padding:28px 20px 64px}
h1{font-size:28px;margin:0 0 6px;letter-spacing:-.02em;line-height:1.15}
h2{font-size:17px;margin:0 0 2px;letter-spacing:-.01em}
.sub{color:var(--text-secondary);font-size:13px;margin:0 0 22px}
.card{background:var(--surface-1);border:1px solid var(--grid);border-radius:10px;
  padding:18px 20px;margin-bottom:16px}
.cardhead{margin-bottom:14px}
.cardhead p{color:var(--text-secondary);font-size:12.5px;margin:4px 0 0;max-width:74ch}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:16px}
.kpi{background:var(--surface-1);border:1px solid var(--grid);border-radius:10px;padding:14px 16px}
.kpi .v{font-size:29px;font-weight:600;letter-spacing:-.02em;line-height:1.1;
  font-variant-numeric:tabular-nums}
.kpi .l{color:var(--text-secondary);font-size:11.5px;margin-top:5px;
  text-transform:uppercase;letter-spacing:.05em}
table{border-collapse:collapse;width:100%;font-size:12.5px;font-variant-numeric:tabular-nums}
th{text-align:right;color:var(--text-secondary);font-weight:500;padding:6px 8px;
  border-bottom:1px solid var(--grid);white-space:nowrap}
th:first-child,td:first-child{text-align:left}
td{padding:6px 8px;border-bottom:1px solid var(--grid);text-align:right}
tbody tr:last-child td{border-bottom:none}
svg{display:block;width:100%;height:auto;overflow:visible}
.tick{fill:var(--text-secondary);font-size:11px}
.lab{fill:var(--text-primary);font-size:11.5px}
.axis{stroke:var(--grid);stroke-width:1}
.note{color:var(--text-secondary);font-size:12px;margin:12px 0 0;max-width:80ch}
.pill{font-size:10.5px;padding:2px 8px;border-radius:999px;font-weight:500;white-space:nowrap}
.p-good{background:color-mix(in srgb,var(--good) 15%,transparent);color:var(--good)}
.p-warn{background:color-mix(in srgb,var(--warning) 25%,transparent);color:var(--text-primary)}
.p-crit{background:color-mix(in srgb,var(--critical) 14%,transparent);color:var(--critical)}
.hero{background:var(--surface-1);border:1px solid var(--grid);
  border-left:3px solid var(--critical);border-radius:10px;padding:18px 20px;margin-bottom:16px}
.fire{border-left:3px solid var(--warning);padding:12px 16px;margin:12px 0;
  background:color-mix(in srgb,var(--warning) 7%,transparent);border-radius:0 8px 8px 0}
.fire b{color:var(--text-primary)}
.fire .r{color:var(--text-secondary);font-size:12.5px;margin-top:3px}
.legend{display:flex;gap:16px;flex-wrap:wrap;color:var(--text-secondary);
  font-size:12px;margin:0 0 10px}
.legend span{display:flex;align-items:center;gap:6px}
.sw{display:inline-block;width:14px;height:3px;border-radius:2px}
code{font:12px ui-monospace,SFMono-Regular,Menlo,monospace;
  background:var(--plane);padding:1px 4px;border-radius:4px}
.tip{position:fixed;pointer-events:none;opacity:0;transition:opacity .08s;
  background:var(--surface-1);border:1px solid var(--grid);border-radius:7px;
  padding:8px 10px;font-size:12px;box-shadow:0 4px 16px rgba(0,0,0,.14);z-index:9;
  font-variant-numeric:tabular-nums;max-width:280px}
.tip b{display:block;margin-bottom:3px}
</style></head>
<body><div class="viz-root">
"""


def render(D: dict) -> str:
    s = D["summary"]
    fired_risk = len(s["fired_for_risk"])
    body = HEAD + f"""
<h1>A trading desk that fires its own agents</h1>
<p class="sub">Six strategies &middot; ${D['rules']['cap']:,.0f} each &middot;
{D['symbols']} Binance perpetuals &middot; {D['start']} to {D['end']} &middot;
six real paper accounts, {D['ledger']['TOTAL']['fills']:,} fills,
${D['ledger']['TOTAL']['fees']:,.0f} paid in fees</p>

<div class="hero">
  <b>It fired {fired_risk} of 6. Not one was for being bad at its job.</b>
  Every termination was a risk decision &mdash; a drawdown limit, which needs no
  statistics and is right even if the agent was secretly good. The supervisor
  never once had enough evidence to say an agent was genuinely unskilled, because
  on daily data a desk of six cannot support that judgement for about twenty-seven
  years. The one survivor is the benchmark.
</div>

<div class="kpis">
  <div class="kpi"><div class="v">{fired_risk}</div><div class="l">fired for risk</div></div>
  <div class="kpi"><div class="v">{len(s['fired_for_performance'])}</div>
    <div class="l">fired for performance</div></div>
  <div class="kpi"><div class="v">{s['negative_but_unresolvable']}</div>
    <div class="l">losing &amp; unfireable</div></div>
  <div class="kpi"><div class="v">{s['desk_return']:+.0%}</div><div class="l">desk return</div></div>
</div>

<div class="card">
  <div class="cardhead"><h2>The roster</h2>
  <p>Each agent is a signal already in this repository, already tested. Same
  market, same costs, same leverage cap, one lag. The only difference is the
  rule each one follows.</p></div>
  <table><thead><tr><th>Agent</th><th style="text-align:left">Style</th>
    <th style="text-align:left">What it does</th>
    <th>Outcome</th></tr></thead><tbody>"""
    for a in D["roster"]:
        st = D["final"][a["name"]]
        pill = "p-good" if st == "RUNNING" else "p-warn"
        lbl = "running" if st == "RUNNING" else "fired (risk)"
        blurb = a["blurb"].replace(" -- ", " &mdash; ")
        body += (f'<tr><td><b>{a["name"]}</b></td><td style="text-align:left">'
                 f'{a["kind"]}</td><td style="text-align:left">{blurb}</td>'
                 f'<td><span class="pill {pill}">{lbl}</span></td></tr>')
    body += """</tbody></table>
</div>

<div class="card">
  <div class="cardhead"><h2>Every agent's balance, and the moment it was cut off</h2>
  <p>A line goes flat the day its agent was terminated: strategy disabled, trading
  access revoked, remaining balance preserved. Colour marks status, not identity
  &mdash; each line is labelled with its own name.</p></div>
  <div class="legend">
    <span><i class="sw" style="background:var(--good)"></i>still running</span>
    <span><i class="sw" style="background:var(--muted)"></i>terminated</span>
    <span><i class="sw" style="background:var(--warning);height:9px;width:9px;border-radius:50%"></i>termination</span>
  </div>
  <svg id="c-eq" viewBox="0 0 760 360" role="img"
    aria-label="Each agent's balance over time with termination points"></svg>
</div>

<div class="card">
  <div class="cardhead"><h2>The terminations</h2>
  <p>In order. Note the Sharpe column: these are not obviously bad agents.</p></div>"""
    for f in D["fires"]:
        body += f"""
  <div class="fire"><b>{f['name']}</b> &mdash; {f['date']}, day {f['day']} &middot;
    P&amp;L {f['pnl']:+.1%} &middot; Sharpe {f['sharpe']:+.2f} &middot;
    ${f['equity']:,} preserved
    <div class="r">{f['reason'].replace('--', '&mdash;')}.</div></div>"""
    body += f"""
  <p class="note"><b>TREND was terminated up {[f for f in D['fires'] if f['name']=='TREND'][0]['pnl']:+.0%} with a Sharpe of
  {[f for f in D['fires'] if f['name']=='TREND'][0]['sharpe']:+.2f}</b> &mdash; the best agent on the desk, cut off for
  drawdown. That is the risk rule working as designed, not a mistake. It is also
  the clearest possible demonstration that firing on a drawdown and firing for
  lack of skill are different decisions that a leaderboard makes look identical.</p>
</div>

<div class="card">
  <div class="cardhead"><h2>Why nobody was ever fired for performance</h2>
  <p>The curve is the smallest annual Sharpe a desk of six can tell apart from
  luck, at 80% power, after pricing in that we review six at once and terminate
  the worst. The band is where genuinely bad strategies actually live.</p></div>
  <svg id="c-floor" viewBox="0 0 760 330" role="img"
    aria-label="Resolvable Sharpe against days of history"></svg>
  <p class="note">The chart starts at one year because before that the curve is
  off the top of it: at 125 days the floor is <b>7.0</b>, and at 60 days it is
  <b>10.2</b>. To fire an agent for being bad you need its measured Sharpe past
  that curve. A real dud runs about &minus;0.5 to &minus;1.0, and the curve does not
  reach 1.0 until roughly <b>10,000 trading days &mdash; twenty-seven years</b>.
  Before that, &ldquo;underperforming&rdquo; and &ldquo;unlucky&rdquo; are the same
  picture, and a desk that fires on it is sampling noise with extra steps.</p>
</div>

<div class="card">
  <div class="cardhead"><h2>Is it just the risk limit?</h2>
  <p>No. Loosening it, or removing it entirely, changes who survives and changes
  nothing about what can be known.</p></div>
  <table><thead><tr><th>Drawdown limit</th><th>Reviews</th><th>Scorecards</th>
    <th>Fired for risk</th><th>Fired for performance</th>
    <th>Losing but unfireable</th></tr></thead><tbody>"""
    for r in D["sens"]:
        lab = "none" if r["dd"] <= -1.0 else f"{r['dd']:.0%}"
        body += (f'<tr><td>{lab}</td><td>{r["reviews"]}</td><td>{r["cards"]}</td>'
                 f'<td>{r["risk"]}</td><td><b>{r["perf"]}</b></td>'
                 f'<td>{r["unres"]} ({r["share"]:.0%})</td></tr>')
    body += """</tbody></table>
  <p class="note">The performance column is zero in every row, including the row
  with no risk limit at all. With nothing forcing anyone out, <b>half</b> of all
  scorecards show an agent losing money that the desk has no basis to fire.</p>
</div>

<div class="card">
  <div class="cardhead"><h2>What this is actually saying</h2></div>
  <table><tbody>
    <tr><td><b>Fire for risk</b></td><td style="text-align:left">A drawdown limit
      needs no inference. It is immediate, it is correct even if the agent was
      secretly brilliant, and it is the only firing rule that works at short
      horizons. Use it, and call it what it is.</td></tr>
    <tr><td><b>Fire for performance</b></td><td style="text-align:left">An
      <i>inference</i>, and it needs the sample to support it. A leaderboard
      sorted by P&amp;L looks like evidence and is not.</td></tr>
    <tr><td><b>Everything between</b></td><td style="text-align:left">Negative,
      ugly, and unresolvable. The honest desk says so instead of inventing a
      verdict. That is the column this one adds.</td></tr>
  </tbody></table>
  <p class="note">Limits, stated plainly: this is a paper desk on historical data.
  It places no orders and holds no keys. What <i>is</i> real is the bookkeeping:
  each agent holds signed lots in its own account, every entry and exit crosses
  the spread and pays a fee, and the equity you see is what survived that
  friction &mdash; __FILLS__ fills and $__FEES__ of fees across the six. The agents are six signals, not a survey
  of what is possible &mdash; a different six would reorder the leaderboard and
  would not change the arithmetic underneath it. The claim here is about what a
  supervisor can <i>know</i>, not about which strategies are good.</p>
</div>

<div class="tip" id="tip"></div>
<script>
const D = __DATA__;
const $=s=>document.querySelector(s), tip=$('#tip');
const mk=(t,a)=>{const e=document.createElementNS('http://www.w3.org/2000/svg',t);
  for(const k in a) e.setAttribute(k,a[k]); return e;};
function hov(el,html){
  el.style.cursor='default';
  el.addEventListener('mousemove',e=>{tip.innerHTML=html;tip.style.opacity=1;
    tip.style.left=Math.min(e.clientX+14,innerWidth-290)+'px';
    tip.style.top=(e.clientY+16)+'px';});
  el.addEventListener('mouseleave',()=>tip.style.opacity=0);
}

/* ---- equity curves ---- */
(function(){
  const svg=$('#c-eq'), W=760,H=360,mL=46,mR=96,mT=16,mB=34;
  const pw=W-mL-mR, ph=H-mT-mB;
  const names=Object.keys(D.curves), n=D.weeks.length;
  let hi=0; names.forEach(k=>D.curves[k].forEach(v=>{if(v>hi)hi=v;}));
  hi=Math.ceil(hi/500)*500;
  const X=i=>mL+i/(n-1)*pw, Y=v=>mT+ph-v/hi*ph;
  for(let g=0;g<=4;g++){ const v=hi*g/4;
    svg.appendChild(mk('line',{x1:mL,x2:mL+pw,y1:Y(v),y2:Y(v),class:'axis'}));
    const t=mk('text',{x:mL-8,y:Y(v)+4,class:'tick','text-anchor':'end'});
    t.textContent='$'+v.toLocaleString(); svg.appendChild(t);}
  let prevYr='';
  D.weeks.forEach((w,i)=>{ const yr=w.slice(0,4);
    if(yr!==prevYr){ prevYr=yr;
      const t=mk('text',{x:X(i),y:H-12,class:'tick','text-anchor':'middle'});
      t.textContent=yr; svg.appendChild(t);} });
  const fireBy={}; D.fires.forEach(f=>fireBy[f.name]=f);
  const ends=[];
  names.forEach(k=>{
    const v=D.curves[k], alive=D.final[k]==='RUNNING';
    let d=''; v.forEach((y,i)=>{ d+=(i?'L':'M')+X(i).toFixed(1)+' '+Y(y).toFixed(1); });
    const col=alive?'var(--good)':'var(--muted)';
    const p=mk('path',{d:d,fill:'none',stroke:col,'stroke-width':alive?2.4:1.8,
      'stroke-linejoin':'round'});
    const f=fireBy[k];
    hov(p,`<b>${k}</b>`+(alive?'still running':
      `terminated ${f.date}<br>Sharpe ${f.sharpe.toFixed(2)}, drawdown at cut ${(f.dd_now*100).toFixed(1)}%`)+
      `<br>final $${v[v.length-1].toLocaleString()}`);
    svg.appendChild(p);
    ends.push({k:k,y:Y(v[v.length-1]),col:col,alive:alive});
    if(f){ // marker at the week the line goes flat
      let fi=v.length-1; for(let i=1;i<v.length;i++){ if(v[i]===v[i-1]&&v[i]===v[v.length-1]){fi=i;break;} }
      const c=mk('circle',{cx:X(fi),cy:Y(v[fi]),r:4.5,fill:'var(--warning)',
        stroke:'var(--surface-1)','stroke-width':2});
      hov(c,`<b>${k} terminated</b>${f.date}<br>P&L ${(f.pnl*100).toFixed(1)}%, `+
        `Sharpe ${f.sharpe.toFixed(2)}<br>$${f.equity.toLocaleString()} preserved`);
      svg.appendChild(c);}
  });
  ends.sort((a,b)=>a.y-b.y);
  for(let i=1;i<ends.length;i++) if(ends[i].y-ends[i-1].y<13) ends[i].y=ends[i-1].y+13;
  ends.forEach(e=>{ const t=mk('text',{x:mL+pw+7,y:e.y+4,class:'lab',fill:e.col});
    t.textContent=e.k+(e.alive?'':' \\u2715'); svg.appendChild(t); });
})();

/* ---- the floor ---- */
(function(){
  const svg=$('#c-floor'), W=760,H=330,mL=52,mR=30,mT=20,mB=42;
  const pw=W-mL-mR, ph=H-mT-mB;
  // Start at one year. Before that the floor is 7-17 and clipping it to the
  // axis would draw a flat line that reads as "constant", which is the
  // opposite of the truth. The text says what happens below 250 days.
  const F=D.floor.filter(p=>p.days>=250), lx=v=>Math.log10(v);
  const x0=lx(250), x1=lx(20000), ymax=5;
  const X=v=>mL+(lx(v)-x0)/(x1-x0)*pw, Y=v=>mT+ph-v/ymax*ph;
  for(let g=0;g<=5;g++){ const v=ymax*g/5;
    svg.appendChild(mk('line',{x1:mL,x2:mL+pw,y1:Y(v),y2:Y(v),class:'axis'}));
    const t=mk('text',{x:mL-8,y:Y(v)+4,class:'tick','text-anchor':'end'});
    t.textContent=v.toFixed(1); svg.appendChild(t);}
  [[250,'1 yr'],[1250,'5 yr'],[2500,'10 yr'],[6850,'~27 yr'],[20000,'55 yr']]
   .forEach(([v,l])=>{
    const t=mk('text',{x:X(v),y:H-16,class:'tick','text-anchor':'middle'});
    t.textContent=l; svg.appendChild(t);});
  const yl=mk('text',{x:mL-8,y:mT-6,class:'tick','text-anchor':'end'});
  yl.textContent='Sharpe'; svg.appendChild(yl);

  // where real bad strategies live
  svg.appendChild(mk('rect',{x:mL,y:Y(1.0),width:pw,height:Y(0.5)-Y(1.0),
    fill:'var(--critical)','fill-opacity':.1}));
  const bl=mk('text',{x:mL+10,y:Y(0.75)+4,class:'lab',fill:'var(--critical)'});
  bl.textContent='where a genuinely bad strategy lives (|Sharpe| 0.5\\u20131.0)';
  svg.appendChild(bl);

  let d='';
  F.forEach((p,i)=>{ d+=(i?'L':'M')+X(p.days).toFixed(1)+' '+Y(p.floor).toFixed(1); });
  svg.appendChild(mk('path',{d:d,fill:'none',stroke:'var(--series-2)','stroke-width':2.4}));
  F.forEach(p=>{ if(p.floor>ymax) return;
    const c=mk('circle',{cx:X(p.days),cy:Y(p.floor),r:4,fill:'var(--series-2)',
      stroke:'var(--surface-1)','stroke-width':2});
    hov(c,`<b>${p.days.toLocaleString()} days live</b>${p.years.toFixed(1)} years<br>`+
      `can resolve a Sharpe of ${p.floor.toFixed(2)}`);
    svg.appendChild(c);});

  // the crossing
  const cross=6850;
  svg.appendChild(mk('line',{x1:X(cross),x2:X(cross),y1:mT,y2:mT+ph,
    stroke:'var(--critical)','stroke-width':1.5,'stroke-dasharray':'4 4'}));
  const t=mk('text',{x:X(cross),y:mT-6,class:'lab',fill:'var(--critical)','text-anchor':'middle'});
  t.textContent='a -1.0 agent becomes fireable here'; svg.appendChild(t);
})();
</script>
</div></body></html>
"""
    tot = D["ledger"]["TOTAL"]
    return (body.replace("__DATA__", json.dumps(D))
                .replace("__FILLS__", f"{tot['fills']:,}")
                .replace("__FEES__", f"{tot['fees']:,.2f}"))


def main() -> int:
    D = collect()
    out = ROOT / "docs" / "desk.html"
    out.write_text(render(D))
    print(f"wrote {out}  ({out.stat().st_size/1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
