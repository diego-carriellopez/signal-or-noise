"""The POC page reimplements the model in JavaScript. Pin the two together.

Reimplementing math in a second language is how two versions drift apart
silently, and the page is the artifact an outsider actually sees. This runs
the page's own JavaScript under node and compares it to Python on every case
the page ships with. The first build failed this check -- the Chebyshev
argument in `erfc` was wrong -- which is the whole reason it exists.
"""
import re
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs" / "poc.html"
TOL = 1e-5

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="node not installed")


def _build_if_missing():
    if not PAGE.exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "build_poc.py")],
                       check=True, cwd=ROOT)


def test_page_javascript_agrees_with_python(tmp_path):
    _build_if_missing()
    html = PAGE.read_text()

    assert "const VEC = " in html, "page lost its embedded reference vectors"
    vec = json.loads(html.split("const VEC = ")[1].split(", TOL =")[0])
    ref = json.loads(html.split("REF = ")[1].split(";")[0])
    assert len(vec) >= 7

    js = html.split("/* ---- normal distribution")[1].split("/* ---- self-check")[0]
    harness = tmp_path / "check.js"
    harness.write_text(
        f"const REF={json.dumps(ref)};\n"
        "/* ---- normal distribution" + js + f"""
const VEC={json.dumps(vec)}, TOL={TOL};
let worst=0, bad=[], n=0;
const cmp=(a,b,k,nm)=>{{
  if(a===null||b===null||!isFinite(a)||!isFinite(b)) return;
  n++; const d=Math.abs(a-b)/Math.max(1,Math.abs(b));
  if(d>worst) worst=d;
  if(d>TOL) bad.push(nm+'.'+k+' js='+a+' py='+b);
}};
VEC.forEach(v=>{{
  const a=assess({{years:v.years,sharpe:v.sharpe,trials:v.trials,ppy:v.ppy,
    autocorr:v.autocorr,skew:v.skew,kurtosis:v.kurtosis}});
  cmp(a.mde,v.mde,'mde',v.name); cmp(a.mde1,v.mde1,'mde1',v.name);
  cmp(a.bench,v.bench,'bench',v.name); cmp(a.dsr.dsr,v.dsr,'dsr',v.name);
  cmp(a.haircut.haircut,v.haircut,'haircut',v.name);
  cmp(a.haircut.sharpe_adj,v.adj,'adj',v.name);
  cmp(a.smoothing.inflation,v.infl,'infl',v.name);
  cmp(a.corrected,v.corrected,'corrected',v.name);
  cmp(isFinite(a.need)?a.need:null,v.need,'need',v.name);
  if(v.verdict){{ n++;
    if(a.verdict!==v.verdict) bad.push(v.name+'.verdict '+a.verdict+'!='+v.verdict); }}
}});
console.log(JSON.stringify({{checks:n,bad:bad,worst:worst}}));
""")
    r = subprocess.run(["node", str(harness)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["checks"] > 200, f"too few comparisons: {out['checks']}"
    assert out["bad"] == [], "\n".join(out["bad"][:12])
    assert out["worst"] < TOL


def test_page_is_current_with_the_module():
    """Rebuilding must not change the page: otherwise the shipped one is stale."""
    _build_if_missing()
    before = PAGE.read_text()
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_poc.py")],
                   check=True, cwd=ROOT, capture_output=True)
    assert PAGE.read_text() == before, (
        "docs/poc.html is stale -- run scripts/build_poc.py and commit it")


def test_page_declares_what_it_cannot_see():
    """The limits paragraph is load-bearing and must not be quietly dropped."""
    html = PAGE.read_text()
    for phrase in ("leverage", "liquidity", "fraud", "not that the money is safe"):
        assert phrase in html, f"missing limitation: {phrase}"


PITCH = ROOT / 'docs' / 'pitch.html'


def _build_pitch_if_missing():
    if not PITCH.exists():
        subprocess.run([sys.executable, str(ROOT / 'scripts' / 'build_pitch.py')],
                       check=True, cwd=ROOT)


def test_the_pitch_does_not_reimplement_the_arithmetic():
    """The failure mode this file exists for, one level up.

    `poc.html` reimplements the model in JavaScript and the test above pins it
    to Python. A pitch page that reimplemented it a THIRD time would be a third
    thing to keep in sync, and the first number to drift would be the one on
    the slide in front of a prospect. So `pitch.html` ships values computed by
    `signal_or_noise/verify.py` at build time and does no arithmetic of its own.
    """
    _build_pitch_if_missing()
    html = PITCH.read_text()
    for banned in ('function assess', 'function mde', 'function erfc',
                   'function ndtri', 'Math.sqrt(2)'):
        assert banned not in html, (
            f'{banned!r} in pitch.html: the pitch has started computing things, '
            f'and now there are two implementations to keep honest')
    # ...and it must not pull the POC in as a script, which was the first
    # version of this page and would have executed HTML as JavaScript.
    assert 'script src=' not in html


def test_the_pitch_shows_the_row_that_fails():
    """The calibration card's value is the row where the tool refuses us.

    Four of the five calibration records are other people's published factors
    and the tool agrees with the literature on all four. The fifth is this
    project's own re-implementation, and it comes back INSUFFICIENT. Dropping
    it, or quietly charging it for one specification instead of the three that
    were run, would turn the card from evidence into decoration -- so the test
    asserts the unflattering row is present and still failing.
    """
    _build_pitch_if_missing()
    html = PITCH.read_text()
    import re
    m = re.search(r'const CAL = (\[.*?\]);', html, re.S)
    assert m, 'pitch.html has no CAL block'
    cal = json.loads(m.group(1))
    assert len(cal) == 5

    ours = [c for c in cal if 'xsmom' in c['name']]
    assert len(ours) == 1, 'our own row has gone missing from the pitch'
    assert ours[0]['trials'] == 3, (
        'our row is charged for fewer specs than were run, which is exactly '
        'the move the card claims not to make')
    assert ours[0]['verdict'] == 'NOT ESTABLISHED'

    published = [c for c in cal if 'xsmom' not in c['name']]
    passes = [c for c in published if c['verdict'] == 'ESTABLISHED']
    fails = [c for c in published if c['verdict'] != 'ESTABLISHED']
    # Two pre-publication samples pass, two post-publication samples do not.
    assert len(passes) == 2 and len(fails) == 2, [c['verdict'] for c in published]
    assert all(int(c['name'].split('-')[-1]) <= 2011 for c in passes), passes


# --- the audit report, which is the thing a client actually receives --------

def test_the_audit_recomputes_instead_of_believing():
    """A client's claimed Sharpe is an input we refuse to use.

    The whole value of the report is that it derives every figure from the
    return series. If it echoed a stated Sharpe anywhere, it would be a
    typesetting service.
    """
    import pandas as pd
    import numpy as np
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_audit

    rng = np.random.default_rng(0)
    idx = pd.date_range("2000-01-31", periods=240, freq="ME")
    r = pd.Series(rng.normal(0.004, 0.02, 240), index=idx)

    d = build_audit.measure(r, "synthetic", 1, "test")
    want = float(r.mean() / r.std() * np.sqrt(12.0))
    assert d["sharpe_raw"] == pytest.approx(want, abs=5e-4)
    assert d["months"] == 240 and d["years"] == pytest.approx(20.0)

    # Percent-scaled input must land on the same Sharpe as fraction-scaled:
    # a factsheet in percent is the common case and a 100x error here would
    # change nothing visible on the page but every verdict on it.
    pcts = build_audit.measure(r * 100.0, "synthetic", 1, "test")
    assert pcts["sharpe_raw"] == pytest.approx(d["sharpe_raw"], abs=1e-9)
    assert pcts["ann_vol"] == pytest.approx(d["ann_vol"], abs=1e-9)


def test_the_audit_gives_both_verdicts_and_disclaims_the_right_things():
    """A verifier that rejects everything is a wall, not a product.

    Both pages are built from the same code path on records whose answers are
    settled in the literature, so this is a calibration check as much as a
    rendering one.
    """
    pages = {
        "docs/audit-example.html": "NOT ESTABLISHED",
        "docs/audit-established.html": "ESTABLISHED",
    }
    for rel, verdict in pages.items():
        path = ROOT / rel
        assert path.exists(), f"{rel} is not built; run scripts/build_audit.py"
        html = path.read_text(encoding="utf-8")
        # Match the verdict banner, not the prose: the disclaimer legitimately
        # contains the words "NOT ESTABLISHED" on both pages, and an earlier
        # version of this test failed on exactly that.
        banner = re.search(r"<b>(ESTABLISHED|NOT ESTABLISHED|IMPLAUSIBLE)</b>", html)
        assert banner and banner.group(1) == verdict, (
            f"{rel}: banner says {banner and banner.group(1)!r}, want {verdict!r}")
        # The report must state the limits of its own claim in its own body,
        # not leave them to a conversation.
        for phrase in ("statement about the",
                       "not advice",
                       "execution cost",
                       "trial count is the one input we cannot verify"):
            assert phrase in html, f"{rel} is missing: {phrase!r}"
        # And it must not have shipped an unresolved f-string placeholder.
        body = html.split("</style>", 1)[1]
        assert not re.findall(r"\{[a-z_\[\]'\" ]+\}", body), rel


def test_the_benchmark_leg_aligns_across_timezones():
    """A silent misalignment would have looked like 'no benchmark supplied'.

    Ken French's monthly series is tz-naive month-end; Tiingo's resampled
    series is tz-aware UTC month-end. A plain `reindex` between the two
    returns nothing at all, and the report then renders the 'no benchmark was
    supplied' card -- a wrong answer that looks exactly like a legitimate one.
    That is the failure mode this test exists for.
    """
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_audit

    rng = np.random.default_rng(7)
    naive = pd.date_range("2000-01-31", periods=120, freq="ME")
    aware = pd.date_range("2000-01-31", periods=120, freq="ME", tz="UTC")
    fund = pd.Series(rng.normal(0.006, 0.04, 120), index=naive)
    bench = pd.Series(rng.normal(0.005, 0.04, 120), index=aware)

    d = build_audit.measure(fund, "fund", 1, "test",
                            benchmark=bench, benchmark_name="BENCH")
    assert "excess_verdict" in d, "the benchmark leg silently did not run"
    assert d["benchmark_months"] == 120

    # And a fund that IS the benchmark must come back with beta 1 and no edge.
    same = build_audit.measure(bench.tz_convert(None), "clone", 1, "test",
                               benchmark=bench, benchmark_name="BENCH")
    assert same["beta"] == pytest.approx(1.0, abs=0.01)
    assert same["excess_sharpe"] == pytest.approx(0.0, abs=1e-6)
    assert same["excess_verdict"] == "NOT ESTABLISHED"


def test_the_tool_discriminates_on_real_funds():
    """Section 22's claim: one of five clears the floor, and none clears SPY.

    The point of this is not the specific funds. It is that a verifier which
    returns NOT ESTABLISHED to every input is indistinguishable from a broken
    one, and nothing before section 22 ruled that out.
    """
    import pandas as pd
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_audit
    from signal_or_noise import tradfi

    wanted = ["MTUM", "DBMF", "QMOM", "KMLM", "CTA", "SPY"]
    if not all((tradfi.ROOT / f"{s}.parquet").exists() for s in wanted):
        pytest.skip("alternative-fund cache not present")

    def monthly(sym):
        px = tradfi.load_daily(sym, start="2000-01-01")["close"]
        return px.resample("ME").last().pct_change().dropna()

    bench = monthly("SPY")
    out = {}
    for sym in wanted[:-1]:
        out[sym] = build_audit.measure(monthly(sym), sym, 1, "test",
                                       benchmark=bench, benchmark_name="SPY")

    standalone = [s for s, d in out.items() if d["verdict"] == "ESTABLISHED"]
    assert standalone, "every fund failed: the tool cannot be shown to discriminate"
    assert standalone == ["MTUM"], standalone

    # ...and the one that passes does so while being the market. That is the
    # finding that put the benchmark leg into the product.
    assert out["MTUM"]["beta"] > 0.9
    assert out["MTUM"]["benchmark_sharpe"] > out["MTUM"]["sharpe_raw"], (
        "MTUM is supposed to be the case where the index beat the fund")
    assert all(d["excess_verdict"] == "NOT ESTABLISHED" for d in out.values())

    # The failures must fail by different margins, or the floor is not reading
    # anything about the individual record.
    needs = sorted(d["years_needed"] for d in out.values())
    assert needs[-1] - needs[0] > 10.0, needs
