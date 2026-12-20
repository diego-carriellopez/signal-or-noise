"""What an agent count costs, in Sharpe.

The "96 AI agents, one trading system" architectures going round have an
intake layer, a research cluster, a validation layer, a risk layer and a
monitoring layer. Every one of those agents answers the same question -- did
the machine do what it was told -- and none of them answers whether what it
was told is true. In particular nothing in those diagrams counts the search.

An agent that proposes strategies is a trial generator. Twelve of them trying
ten ideas each is a hundred and twenty trials, and the best of a hundred and
twenty null strategies has a Sharpe well above zero. This script prices that:
how high the bar sits as a function of how many agents are looking.

Two things make the answer honest rather than rhetorical.

The redundancy is measured, not assumed. Agents drawing on the same textbook
propose overlapping bets, so n agents are worth fewer than n independent
trials -- and crediting them with that discount LOWERS the bar, which is the
charitable direction. We measure the discount on the only grid we have: the
54 rules of FINDINGS section 25, subsampled, with the effective trial count
computed from the correlation eigenvalues at each size.

And the answer does not depend on bar size. The detection floor and the
selection benchmark both scale with calendar time, not with sampling
frequency, so a system trading M1 bars faces the same bar as one trading
daily. `--check-invariance` demonstrates that rather than asserting it.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from signal_or_noise import portfolio, verify            # noqa: E402

KS = (2, 3, 4, 6, 9, 12, 18, 24, 32, 40, 48, 54)
AGENTS = (1, 2, 4, 8, 12, 24, 48, 96)
CLAIMS = (1.0, 1.5, 2.0, 3.0)
YEARS = 3.0
PPY = 365.0


def grid_returns(costs=None) -> pd.DataFrame:
    """The section 25 rule grid, one return column per rule."""
    import prompt_agents as PA
    closes = pickle.loads(
        (ROOT / "data/_universe/panel_1d.pkl").read_bytes()).closes()
    costs = costs or portfolio.Costs(0.0005, 0.0002, False)
    _, rets = PA.evaluate(PA.build_grid(), closes, costs)
    return rets.loc[:, rets.std() > 0]


def measure_redundancy(rets: pd.DataFrame, ks=KS, draws: int = 200,
                       seed: int = 0) -> pd.DataFrame:
    """Effective trials among k rules drawn at random, for a range of k.

    At k equal to the whole grid there is only one subset, so one draw.
    """
    rng = np.random.default_rng(seed)
    m = rets.shape[1]
    rows = []
    for k in ks:
        if k > m:
            continue
        n_draws = 1 if k == m else draws
        vals = [verify.effective_trials(
            rets.iloc[:, rng.choice(m, size=k, replace=False)])
            for _ in range(n_draws)]
        v = np.asarray(vals, dtype=float)
        rows.append({"k": k, "meff": float(v.mean()), "sd": float(v.std()),
                     "ratio": float(v.mean() / k), "draws": n_draws})
    return pd.DataFrame(rows).set_index("k")


def fit_exponent(red: pd.DataFrame) -> dict:
    """Fit M_eff on the measured points, two ways, and keep both.

    One strategy is exactly one trial, so M_eff = k**a through the origin in
    logs is the form the constraint demands. The unconstrained fit does not
    agree: it wants a positive intercept, meaning the measured curve is
    flatter than any pure power law through (1, 1). Rather than choose, both
    are carried, and the bar is reported as the bracket between them. The
    unconstrained fit predicts FEWER independent trials out at large k, so it
    gives the lower bar -- which is the charitable direction and therefore
    the one the headline uses.
    """
    x = np.log(red.index.to_numpy(dtype=float))
    y = np.log(red["meff"].to_numpy())
    a0 = float((x @ y) / (x @ x))
    slope, intercept = np.polyfit(x, y, 1)

    def r2(pred):
        return 1.0 - float(((y - pred) ** 2).sum()) / float(
            ((y - y.mean()) ** 2).sum())

    return {"exponent": a0, "r2": r2(a0 * x),
            "max_abs_resid": float(np.abs(y - a0 * x).max()),
            "free_slope": float(slope), "free_intercept": float(intercept),
            "free_scale": float(np.exp(intercept)),
            "free_r2": r2(slope * x + intercept),
            "k_max_measured": int(red.index.max())}


def effective(n_trials: float, fit: dict, charitable: bool = True) -> float:
    """Independent trials among `n_trials` correlated ones.

    Never more than n, never fewer than one. `charitable` picks the
    unconstrained fit, which predicts fewer independent trials at large n and
    so sets a lower bar for the system being questioned.
    """
    m = (fit["free_scale"] * n_trials ** fit["free_slope"] if charitable
         else n_trials ** fit["exponent"])
    return float(min(max(m, 1.0), float(n_trials)))


def bar(years: float, n_eff: float, ppy: float = PPY) -> dict:
    """The two bars a claim has to clear, at `n_eff` independent trials."""
    n_obs = years * ppy
    n = max(int(round(n_eff)), 1)
    return {"noise": float(verify.selection_benchmark(n, n_obs, ppy)),
            "floor": float(verify.minimum_detectable_sharpe(years, n, ppy))}


def agents_table(years: float, ideas: int, fit: dict,
                 agents=AGENTS, ppy: float = PPY) -> pd.DataFrame:
    """The bar, agent count by agent count, at `ideas` proposals each.

    `noise`/`floor` credit the agents with the measured redundancy;
    `noise_hi`/`floor_hi` credit them with none. The truth is inside.
    """
    rows = []
    for k in agents:
        n = k * ideas
        lo = bar(years, effective(n, fit, True), ppy)      # most charitable
        hi = bar(years, float(n), ppy)                     # no discount at all
        rows.append({"agents": k, "trials": n,
                     "independent": round(effective(n, fit, True), 1),
                     "noise": round(lo["noise"], 3),
                     "noise_hi": round(hi["noise"], 3),
                     "floor": round(lo["floor"], 3),
                     "floor_hi": round(hi["floor"], 3)})
    return pd.DataFrame(rows).set_index("agents")


def breaking_agents(years: float, sharpe: float, ideas: int,
                    fit: dict, ppy: float = PPY) -> dict:
    """How many agents it takes before `sharpe` stops clearing its own floor.

    `breaking_trial_count` works in independent trials, so the answer is
    inverted back through the measured redundancy to reach a headcount.
    """
    m = verify.breaking_trial_count(years, sharpe, ppy)
    if m is None:
        return {"sharpe": sharpe, "independent": None, "trials": None,
                "agents": None, "note": "below its floor at a single trial"}
    nominal = (m / fit["free_scale"]) ** (1.0 / fit["free_slope"])
    return {"sharpe": sharpe, "independent": int(m),
            "trials": float(nominal), "agents": nominal / ideas, "note": ""}


def invariance(years: float, n_eff: float) -> pd.DataFrame:
    """The same bar computed at four sampling frequencies."""
    rows = []
    for label, ppy in (("hourly", 365 * 24.0), ("4-hourly", 365 * 6.0),
                       ("daily (crypto)", 365.0), ("daily (equities)", 252.0),
                       ("monthly", 12.0)):
        b = bar(years, n_eff, ppy)
        rows.append({"bars": label, "obs": int(years * ppy),
                     "noise": round(b["noise"], 4),
                     "floor": round(b["floor"], 4)})
    return pd.DataFrame(rows).set_index("bars")



# --- the chart ------------------------------------------------------------
# Series colours are slots 1 and 2 of the dark categorical theme, validated
# against this page's card surface (#0e131d): lightness band, chroma floor,
# CVD separation 27.5, normal-vision 33.3, contrast all pass. Both lines are
# also named at their right-hand ends, so identity never rests on colour.
BLUE, ORANGE = "#338ced", "#e76624"
SURFACE, PAGE, INK, MUTE = "#0e131d", "#080a10", "#e8ecf4", "#8b96ab"

CHART_CSS = """
*{box-sizing:border-box}
body{background:%(page)s;color:%(ink)s;margin:0;padding:40px 24px 64px;
  font:16px/1.55 ui-sans-serif,system-ui,'Segoe UI',Roboto,sans-serif}
.w{max-width:980px;margin:0 auto}
h1{font-size:30px;line-height:1.15;margin:0 0 10px;letter-spacing:-.01em}
p.sub{color:%(mute)s;margin:0 0 26px;max-width:66ch}
.card{background:%(surface)s;border:1px solid #1b2231;border-radius:18px;
  padding:22px 20px 14px;margin-bottom:22px}
.lg{display:flex;gap:22px;flex-wrap:wrap;margin:0 0 6px;padding:0 6px;
  font-size:14px;color:%(mute)s;align-items:center}
.lg i{display:inline-block;width:22px;height:3px;border-radius:2px;
  margin-right:8px;vertical-align:middle}
.lg b{color:%(ink)s;font-weight:600}
svg{display:block;width:100%%;height:auto}
.gl{stroke:#1b2231;stroke-width:1}
.ax{fill:%(mute)s;font-size:13px}
.dl{font-size:14px;font-weight:700}
.hit{fill:transparent;cursor:crosshair}
table{border-collapse:collapse;width:100%%;font-size:15px}
caption{text-align:left;color:%(mute)s;font-size:14px;padding:0 0 12px}
th,td{padding:11px 10px;border-top:1px solid #1b2231;text-align:right;
  font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}
thead th{border-top:0;color:%(mute)s;font-weight:600;font-size:13px;
  text-transform:uppercase;letter-spacing:.06em}
.note{color:%(mute)s;font-size:14px;max-width:72ch;margin:18px 0 0}
""" % {"page": PAGE, "ink": INK, "mute": MUTE, "surface": SURFACE}


def chart_svg(curve: list[dict], single: float, anchors=(1, 12, 96)) -> str:
    """Two bands and two lines over a log agent axis.

    `curve` is one row per agent count, each carrying the charitable and the
    no-discount bar. The band between them is the honest width of the answer;
    drawing only one edge would be picking a side of an extrapolation.
    """
    W, H = 920, 500
    L, R, T, B = 62, 196, 26, 54
    xs = [c["agents"] for c in curve]
    lo, hi = float(min(xs)), float(max(xs))
    ymax = 4.0

    def px(a):
        return L + (np.log(a) - np.log(lo)) / (np.log(hi) - np.log(lo)) * (W - L - R)

    def py(v):
        return T + (1.0 - v / ymax) * (H - T - B)

    def band(key):
        up = " ".join(f"{px(c['agents']):.1f},{py(c[key + '_hi']):.1f}"
                      for c in curve)
        dn = " ".join(f"{px(c['agents']):.1f},{py(c[key]):.1f}"
                      for c in reversed(curve))
        return f"{up} {dn}"

    def line(key):
        return " ".join(f"{px(c['agents']):.1f},{py(c[key]):.1f}" for c in curve)

    g = []
    for v in (0, 1, 2, 3, 4):
        y = py(v)
        g.append(f'<line class="gl" x1="{L}" y1="{y:.1f}" x2="{W-R}" y2="{y:.1f}"/>')
        g.append(f'<text class="ax" x="{L-12}" y="{y+4:.1f}" '
                 f'text-anchor="end">{v}.0</text>')
    for a in (1, 2, 4, 8, 16, 32, 64, 96):
        if not lo <= a <= hi:
            continue
        g.append(f'<text class="ax" x="{px(a):.1f}" y="{H-B+24}" '
                 f'text-anchor="middle">{a}</text>')

    # the reference rule: one strategy, declared in advance
    ys = py(single)
    g.append(f'<line x1="{L}" y1="{ys:.1f}" x2="{W-R}" y2="{ys:.1f}" '
             f'stroke="{MUTE}" stroke-width="1" stroke-dasharray="5 5"/>')
    g.append(f'<text class="ax" x="{L+10}" y="{ys-9:.1f}">'
             f'one strategy, declared in advance &#8212; {single:.2f}</text>')

    for key, col, name in (("floor", ORANGE, ("Sharpe needed", "to prove it")),
                           ("noise", BLUE, ("Sharpe", "luck supplies"))):
        g.append(f'<polygon points="{band(key)}" fill="{col}" '
                 f'fill-opacity="0.18"/>')
        g.append(f'<polyline points="{line(key)}" fill="none" stroke="{col}" '
                 f'stroke-width="2"/>')
        last = curve[-1]
        mid = (last[key] + last[key + "_hi"]) / 2.0
        x, y = W - R + 14, py(mid) - 3
        g.append(f'<text class="dl" x="{x}" y="{y:.1f}" fill="{col}">'
                 f'<tspan x="{x}">{name[0]}</tspan>'
                 f'<tspan x="{x}" dy="18">{name[1]}</tspan></text>')

    by = {c["agents"]: c for c in curve}
    for a in anchors:
        c = by.get(a)
        if c is None:
            continue
        g.append(f'<line x1="{px(a):.1f}" y1="{T}" x2="{px(a):.1f}" '
                 f'y2="{H-B}" stroke="#2a3344" stroke-width="1"/>')
        for key, col in (("floor", ORANGE), ("noise", BLUE)):
            for sub in (key, key + "_hi"):
                g.append(f'<circle cx="{px(a):.1f}" cy="{py(c[sub]):.1f}" '
                         f'r="4.5" fill="{col}" stroke="{SURFACE}" '
                         f'stroke-width="2"/>')
        g.append(
            f'<rect class="hit" x="{px(a)-16:.1f}" y="{T}" width="32" '
            f'height="{H-T-B}"><title>{a} agent(s), {c["trials"]:,} proposals'
            f'\n{c["independent"]:.0f} independent after the measured overlap'
            f'\nluck supplies {c["noise"]:.2f} to {c["noise_hi"]:.2f}'
            f'\nproof needs {c["floor"]:.2f} to {c["floor_hi"]:.2f}</title>'
            f'</rect>')

    g.append(f'<text class="ax" x="{(L+W-R)/2:.0f}" y="{H-6}" '
             f'text-anchor="middle">research agents, each proposing ten '
             f'strategies (log scale)</text>')
    g.append(f'<text class="ax" x="{L-44}" y="{(T+H-B)/2:.0f}" '
             f'text-anchor="middle" transform="rotate(-90 {L-44} '
             f'{(T+H-B)/2:.0f})">annualised Sharpe</text>')
    return (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="The Sharpe a '
            f'claim must show rises with the number of searching agents">'
            + "".join(g) + "</svg>")


def chart(D: dict, out: Path) -> Path:
    """The page: the curve, its legend, and the same numbers as a table."""
    curve, fit = D["curve"], D["fit"]
    rows = "".join(
        f'<tr><td>{r["agents"]}</td><td>{r["trials"]:,}</td>'
        f'<td>{r["independent"]:.0f}</td>'
        f'<td>{r["noise"]:.2f} &ndash; {r["noise_hi"]:.2f}</td>'
        f'<td>{r["floor"]:.2f} &ndash; {r["floor_hi"]:.2f}</td></tr>'
        for r in D["table"])
    single = D["single"]["floor"]
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>What an agent count costs, in Sharpe</title>
<style>{CHART_CSS}</style></head><body><div class="w">
<h1>Every agent that proposes a strategy raises the bar its winner has to clear</h1>
<p class="sub">A research agent is a trial generator. The best of many null
strategies has a Sharpe well above zero, so the more agents look, the higher a
result must score before it means anything. Measured over
{D['years']:.0f} years at {D['ideas']} proposals per agent.</p>

<div class="card">
<div class="lg">
  <span><i style="background:{ORANGE}"></i><b>Sharpe needed to prove it</b>
    &mdash; detection floor, 80% power</span>
  <span><i style="background:{BLUE}"></i><b>Sharpe luck supplies</b>
    &mdash; best of the search under the null</span>
  <span><i style="background:{MUTE};height:1px"></i>one strategy, declared in advance</span>
</div>
{chart_svg(curve, single)}
</div>

<div class="card"><table>
<caption>Each band runs from crediting the agents with the overlap measured on
our own 54-rule grid, to crediting them with none. The truth is inside.</caption>
<thead><tr><th>Agents</th><th>Proposals</th><th>Independent</th>
<th>Luck supplies</th><th>Proof needs</th></tr></thead>
<tbody>{rows}</tbody></table></div>

<p class="note"><b>How the overlap was measured.</b> Agents drawing on the same
textbook propose the same bets, so n proposals are worth fewer than n
independent trials &mdash; and granting that discount <i>lowers</i> the bar,
which is the charitable direction. We measured it by subsampling the 54 rules
of FINDINGS &sect;25 and taking the effective trial count from the correlation
eigenvalues at each size: M_eff = {fit['free_scale']:.2f} &middot;
k<sup>{fit['free_slope']:.3f}</sup> (r&sup2; {fit['free_r2']:.4f}). Everything
past k&nbsp;=&nbsp;{fit['k_max_measured']} is extrapolation, which is why the
no-discount edge is drawn too.</p>
<p class="note"><b>Bar size does not enter.</b> Both curves scale with calendar
time rather than sampling frequency, so a system trading one-minute bars faces
the same bar as one trading daily. <code>agent_count.py --check-invariance</code>
shows it.</p>
</div></body></html>"""
    out.write_text(html)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", type=float, default=YEARS,
                    help="research window the claim is measured over")
    ap.add_argument("--ideas", type=int, default=10,
                    help="strategies each research agent proposes")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--check-invariance", action="store_true")
    ap.add_argument("--json", type=Path,
                    default=ROOT / "docs" / "agent-count.json")
    ap.add_argument("--chart", action="store_true",
                    help="also write docs/agent-count.html")
    a = ap.parse_args(argv)

    print("measuring redundancy on the section 25 grid ...")
    rets = grid_returns()
    red = measure_redundancy(rets, draws=a.draws)
    fit = fit_exponent(red)
    print(f"\n{rets.shape[1]} rules, {rets.shape[0]} bars\n")
    print(red.to_string(float_format=lambda v: f"{v:8.3f}"))
    print(f"\nthrough the origin:  M_eff = k ** {fit['exponent']:.3f}        "
          f"(r2 {fit['r2']:.4f}, worst residual {fit['max_abs_resid']:.3f})")
    print(f"unconstrained:       M_eff = {fit['free_scale']:.3f} * "
          f"k ** {fit['free_slope']:.3f}   (r2 {fit['free_r2']:.4f})")
    print(f"\nThe two disagree: the unconstrained fit wants a scale of "
          f"{fit['free_scale']:.2f}, not 1, so the measured curve is flatter "
          f"than any\npower law through (1, 1). Both are carried below. "
          f"Everything past k = {fit['k_max_measured']} is extrapolation.")

    print(f"\n\nTHE BAR, at {a.ideas} ideas per agent, "
          f"over {a.years:.0f} years\n")
    tab = agents_table(a.years, a.ideas, fit)
    print(tab.to_string())
    one = bar(a.years, 1.0)
    print(f"\n`noise`/`floor` credit the agents with the measured redundancy; "
          f"`_hi` credits them with none.")
    print(f"A single pre-registered strategy, for comparison: "
          f"noise {one['noise']:.3f}, floor {one['floor']:.3f}")

    print(f"\n\nWHERE A CLAIM BREAKS, over {a.years:.0f} years\n")
    brk = [breaking_agents(a.years, s, a.ideas, fit) for s in CLAIMS]
    for b in brk:
        if b["agents"] is None:
            print(f"  Sharpe {b['sharpe']:.1f}: {b['note']}")
        else:
            who = ("fewer than one agent" if b["agents"] < 1 else
                   f"{b['agents']:,.1f} agents")
            print(f"  Sharpe {b['sharpe']:.1f}: survives {b['independent']:,} "
                  f"independent trials = {b['trials']:,.0f} proposals "
                  f"= {who}")

    if a.check_invariance:
        print("\n\nTHE ANSWER DOES NOT DEPEND ON BAR SIZE\n")
        ne = effective(12 * a.ideas, fit)
        print(f"(12 research agents, {a.ideas} ideas each "
              f"= {ne:.1f} independent trials)\n")
        print(invariance(a.years, ne).to_string())

    # One row per agent count the chart draws, so the curve is data rather
    # than a shape the renderer invents between the anchors.
    dense = agents_table(a.years, a.ideas, fit,
                         agents=tuple(range(1, 97))).reset_index()
    D = {"n_rules": int(rets.shape[1]), "bars": int(rets.shape[0]),
         "years": a.years, "ideas": a.ideas,
         "redundancy": red.reset_index().to_dict("records"),
         "fit": fit, "table": tab.reset_index().to_dict("records"),
         "curve": dense.to_dict("records"),
         "single": one, "breaking": brk}
    if a.json:
        a.json.write_text(json.dumps(D, indent=1))
        print(f"\nwrote {a.json.relative_to(ROOT)}")
    if a.chart:
        out = chart(D, ROOT / "docs" / "agent-count.html")
        print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
