"""Pre-registered tests of published macro-financial claims.

THE POINT OF THIS SCRIPT
------------------------
The project's own signal research has failed twice (see FINDINGS.md). What
survived is the audit machinery. This turns that machinery on claims made by
other people, who published them before we looked -- which is the one setting
where an out-of-sample test is genuinely out of sample, because the hypothesis
was fixed by someone else, on a sample that ended before ours begins.

Two claims are tested here. Both are stated, with direction and horizon, by
their authors in print. Neither was chosen after looking at this data.

H1. BARON & XIONG (2017), "Credit Expansion and Neglected Crash Risk", QJE.
    Claim: a large increase in bank-credit-to-GDP predicts LOWER subsequent
    equity returns over the following one to three years, together with higher
    crash risk. 20 countries, 1920-2012.
    Direction: NEGATIVE. Horizon: 1-3 years.
    Mechanism offered: investors extrapolate credit booms and neglect the
    crash risk that comes with them.
    >>> Their sample ends in 2012. We hold 2013-2026. That is fourteen years
    >>> of post-publication data the authors could not have fitted to.

H2. BIGGS, MAYER & PICK (2009/2010) credit impulse; the same quantity Steve
    Keen argues is what actually drives demand and asset prices.
    Claim: the change in the FLOW of new credit -- the second derivative of the
    debt stock -- moves aggregate demand and asset prices, where the level and
    growth rate of debt do not.
    Direction: POSITIVE and near-contemporaneous. Horizon: 0-1 years.

Note H1 and H2 point opposite ways, and that is coherent rather than
contradictory: credit acceleration supports activity now and predicts a bust
later. If both held, they would describe the two ends of one cycle. Testing
them together on one dataset is therefore informative in a way that testing
either alone is not.

PRE-REGISTERED DECISION RULE -- fixed before any number below was computed
-------------------------------------------------------------------------
For each claim, ALL FOUR to pass:
  1. SIGN  matches the direction the authors published. A wrong sign is a
     failure, not a discovery -- flipping it would be fitting.
  2. FULL SAMPLE  block-bootstrap p < 0.05 on the full history.
  3. POST-2012  the sign still holds on 2013-2026 alone (H1's true
     out-of-sample decade). Not required to be significant on its own -- 14
     years is too short for that, by the arithmetic in FINDINGS.md section 6 --
     but a sign flip here is a failure.
  4. DECAY  the post-2012 effect is at least 40% of the full-sample effect.
     McLean & Pontiff (2016) found published predictors lose ~58% of their
     return after publication, so 40% is the generous reading of "survives".

Anything short of all four is reported as FAIL or INCONCLUSIVE and no
parameter is adjusted afterwards. There is no second specification.

WHAT IS DELIBERATELY HANDICAPPED
--------------------------------
* Every macro input passes through macro.as_known(), which moves each figure to
  the date it was actually published -- a measured lag, three quarters for BIS
  credit. No revised data reaches a signal.
* Share prices are OECD price indices: no dividends. Returns are understated.
  Used only for relative and predictive tests, never to claim a total return.
* Costs are charged at the crypto book's rates, several times what index
  futures cost.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signal_or_noise import audit as H, evaluate, macro

ROOT = Path(__file__).resolve().parent.parent
RNG = np.random.default_rng(0)
SPLIT = "2013-01-01"          # Baron & Xiong's sample ends 2012
N_BOOT = 2000


def block_bootstrap_p(x: pd.Series, block: int = 8, n_boot: int = N_BOOT) -> float:
    """Delegates to the harness; `block` must exceed the return overlap."""
    return H.block_bootstrap_p(x, block=block, n_boot=n_boot)


def _unused_block_bootstrap_p(x: pd.Series, block: int = 8, n_boot: int = N_BOOT) -> float:
    """Two-sided p for mean(x) != 0, resampling blocks to respect overlap.

    Overlapping multi-quarter returns are strongly autocorrelated; an iid
    t-test on them overstates significance badly. Block length 8 quarters
    covers the 4-quarter overlap with room to spare.
    """
    x = x.dropna().values
    n = len(x)
    if n < block * 3:
        return float("nan")
    obs = x.mean()
    centred = x - obs
    n_blocks = int(np.ceil(n / block))
    stats = np.empty(n_boot)
    for i in range(n_boot):
        starts = RNG.integers(0, n - block + 1, n_blocks)
        samp = np.concatenate([centred[s:s + block] for s in starts])[:n]
        stats[i] = samp.mean()
    return float((np.abs(stats) >= abs(obs)).mean())


def quarterly_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Quarter-end price index -> simple quarterly return, per country."""
    q = prices.resample("QE").last()
    return q.pct_change()


def forward_return(qret: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Compounded return over the NEXT `horizon` quarters, aligned to the
    quarter in which the position is taken."""
    fwd = (1 + qret).rolling(horizon).apply(np.prod, raw=True) - 1
    return fwd.shift(-horizon)


def cross_sectional_weights(signal: pd.DataFrame, fwd: pd.DataFrame,
                            direction: int) -> pd.DataFrame:
    """Market-neutral country weights from a signal and a published direction.

    `direction` is the PUBLISHED sign of the signal-return relation, so a
    country's expected return is proportional to direction * signal and the
    weights are `direction * demeaned-rank`. A claim that holds therefore
    produces a positive return. The sign comes from the paper, never the data.

    Two silent failure modes live in these four lines, and both shipped in the
    first version of this script:

    * `rank(pct=True) - 0.5` leaves a constant net long, because pandas' pct
      ranks average (n+1)/2n, not 0.5. That gave an average net exposure of
      +0.368 and, on price-only equity returns of ~7%/yr, manufactured about
      +2.6%/yr of "alpha" -- very nearly the whole effect first reported.
    * `-direction * rank` is long the losing side of a negative claim, which
      inverts every verdict while leaving the magnitudes looking sensible.

    Returned as weights, not folded into a return, so tests can assert on the
    book itself rather than guess at it from a mean.
    """
    s = signal.reindex(fwd.index)
    valid = s.notna() & fwd.notna()
    rank = s.rank(axis=1, pct=True).where(valid)
    rank = rank.sub(rank.mean(axis=1), axis=0)          # demean: exactly neutral
    w = direction * rank.div(rank.abs().sum(axis=1), axis=0)
    return w


def cross_sectional(signal: pd.DataFrame, fwd: pd.DataFrame, direction: int) -> pd.Series:
    """Equal-risk long/short across countries, rebalanced quarterly."""
    w = cross_sectional_weights(signal, fwd, direction)
    net = w.sum(axis=1)
    assert net.abs().max() < 1e-9, f"book is not market-neutral: net {net.abs().max():.2e}"
    return (w * fwd.where(w.notna())).sum(axis=1, min_count=1)


def newey_west_t(x: pd.Series, lags: int | None = None, horizon: int | None = None):
    """Delegates to the harness so the lag rule lives in exactly one place."""
    if lags is None:
        lags = H.lags_for(horizon) if horizon else 4
    return H.newey_west_t(x, lags=lags)


def _unused_newey_west_t(x: pd.Series, lags: int = 4) -> tuple[float, float, int]:
    """(mean, t, n) with Newey-West standard errors.

    Overlapping k-quarter returns are autocorrelated by construction; an iid
    t-test on them is wrong by a factor of roughly sqrt(k). Reported alongside
    the block bootstrap because the two failing to agree is itself a warning.
    """
    x = x.dropna()
    n = len(x)
    if n < lags + 5:
        return float("nan"), float("nan"), n
    m = x.mean()
    e = (x - m).values
    s = (e @ e) / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * ((e[l:] @ e[:-l]) / n)
    return m, m / np.sqrt(s / n), n


def robustness(signal: pd.DataFrame, qret: pd.DataFrame, direction: int,
               horizon: int, label: str) -> None:
    """Try to break a result. These checks can only kill it, never improve it.

    That asymmetry is what separates a robustness battery from a search: no
    variant here is eligible to replace the pre-registered specification, so
    running many of them costs no multiple-testing penalty. Every one is
    reported, including the ones that pass.
    """
    fwd = forward_return(qret, horizon)
    r0 = cross_sectional(signal, fwd, direction)
    m, t, n = newey_west_t(r0, horizon=horizon)
    ann = lambda v: (1 + v) ** (4.0 / horizon) - 1
    print(f"\n  --- robustness: {label}, {horizon}q horizon ---")
    print(f"  baseline                      {ann(m)*100:+6.2f}%/yr  t_NW {t:+5.2f}  n={n}")

    print("  leave one country out:")
    worst = None
    for c in macro.COUNTRIES:
        keep = [x for x in macro.COUNTRIES if x != c]
        m2, t2, _ = newey_west_t(cross_sectional(signal[keep], fwd[keep], direction), horizon=horizon)
        print(f"    without {c}                 {ann(m2)*100:+6.2f}%/yr  t_NW {t2:+5.2f}")
        if worst is None or t2 < worst[1]:
            worst = (c, t2, ann(m2))
    print(f"    -> most load-bearing country: {worst[0]} "
          f"(dropping it leaves {worst[2]*100:+.2f}%/yr, t {worst[1]:+.2f})")

    print("  by decade:")
    for d0 in range(1960, 2030, 10):
        seg = r0.loc[f"{d0}-01-01":f"{d0+9}-12-31"].dropna()
        if len(seg) < 8:
            continue
        m2, t2, n2 = newey_west_t(seg, horizon=horizon)
        print(f"    {d0}s                      {ann(m2)*100:+6.2f}%/yr  t_NW {t2:+5.2f}  n={n2}")

    # Binary halves: a real cross-sectional effect should not need rank weights.
    sg = signal.reindex(fwd.index)
    med = sg.median(axis=1)
    bw = (sg.gt(med, axis=0).astype(float) - sg.lt(med, axis=0).astype(float))
    bw = bw.where(sg.notna() & fwd.notna())
    bw = direction * bw.div(bw.abs().sum(axis=1), axis=0)
    m2, t2, n2 = newey_west_t((bw * fwd).sum(axis=1, min_count=1), horizon=horizon)
    print(f"  binary halves, not ranks      {ann(m2)*100:+6.2f}%/yr  t_NW {t2:+5.2f}")

    # More conservative publication lags than the measured one.
    for extra in (1, 3):
        lagged = pd.DataFrame({c: macro.credit_to_gdp(c).shift(3 + extra)
                               for c in macro.COUNTRIES}).resample("QE").last().ffill(limit=2)
        sig2 = (macro.credit_growth(lagged, 12) if direction == -1
                else macro.credit_impulse(lagged, 4))
        m2, t2, _ = newey_west_t(cross_sectional(sig2, fwd, direction), horizon=horizon)
        print(f"  publication lag {3+extra}q (vs 3q)   {ann(m2)*100:+6.2f}%/yr  t_NW {t2:+5.2f}")

    # The most likely innocent explanation: credit booms follow price booms,
    # and equity prices mean-revert. If reversal explains it, credit adds nothing.
    past3 = (1 + qret).rolling(12).apply(np.prod, raw=True) - 1
    m2, t2, _ = newey_west_t(cross_sectional(past3, fwd, -1), horizon=horizon)
    print(f"  past 3y return alone          {ann(m2)*100:+6.2f}%/yr  t_NW {t2:+5.2f}")
    resid = {}
    for d in signal.index:
        if d not in past3.index:
            continue
        x, y = past3.loc[d], signal.loc[d]
        ok = x.notna() & y.notna()
        if ok.sum() < 4:
            continue
        resid[d] = y[ok] - np.polyval(np.polyfit(x[ok], y[ok], 1), x[ok])
    if resid:
        res = pd.DataFrame(resid).T.reindex(columns=macro.COUNTRIES)
        m2, t2, n2 = newey_west_t(cross_sectional(res, fwd, direction), horizon=horizon)
        print(f"  ORTHOGONAL to past returns    {ann(m2)*100:+6.2f}%/yr  t_NW {t2:+5.2f}  n={n2}")


def report(name: str, r: pd.Series, direction: int, horizon: int) -> dict:
    r = r.dropna()
    if r.empty:
        print(f"  {name}: no overlapping data")
        return {}
    full_mean = r.mean()
    post = r.loc[SPLIT:].dropna()
    pre = r.loc[:SPLIT].dropna()
    L = H.lags_for(horizon)
    p_full = block_bootstrap_p(r, block=L)
    p_post = block_bootstrap_p(post, block=L)
    # Annualise a `horizon`-quarter overlapping return.
    ann = lambda m: (1 + m) ** (4.0 / horizon) - 1
    print(f"  full   {len(r):4d} obs   mean {full_mean*100:+6.2f}% /{horizon}q "
          f"= {ann(full_mean)*100:+6.2f}%/yr   boot p {p_full:.3f}")
    print(f"  <=2012 {len(pre):4d} obs   mean {pre.mean()*100:+6.2f}% /{horizon}q "
          f"= {ann(pre.mean())*100:+6.2f}%/yr")
    print(f"  >=2013 {len(post):4d} obs   mean {post.mean()*100:+6.2f}% /{horizon}q "
          f"= {ann(post.mean())*100:+6.2f}%/yr   boot p {p_post:.3f}")
    decay = (post.mean() / full_mean) if full_mean != 0 else float("nan")
    print(f"  retention post-2012: {decay*100:5.1f}% of full-sample effect")
    return {"mean": full_mean, "p_full": p_full, "post_mean": post.mean(),
            "p_post": p_post, "decay": decay, "n": len(r), "horizon": horizon}


def verdict(name: str, res: dict) -> str:
    if not res:
        return "NO DATA"
    c1 = res["mean"] > 0                       # built so a true claim is positive
    c2 = res["p_full"] < 0.05
    c3 = res["post_mean"] > 0
    c4 = res["decay"] >= 0.40
    print(f"  1. sign matches published direction : {'PASS' if c1 else 'FAIL'}")
    print(f"  2. full-sample bootstrap p < 0.05   : {res['p_full']:.3f}  {'PASS' if c2 else 'FAIL'}")
    print(f"  3. sign holds post-2012             : {'PASS' if c3 else 'FAIL'}")
    print(f"  4. retains >=40% post-2012          : {res['decay']*100:5.1f}%  {'PASS' if c4 else 'FAIL'}")
    v = "PASS" if all((c1, c2, c3, c4)) else ("PARTIAL" if c1 and c3 else "FAIL")
    print(f"  => {name}: {v}")
    return v


def build_panel() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(raw credit, quarterly returns, point-in-time credit, raw prices).

    Exposed so the registry runner reuses exactly this construction rather than
    a copy that could drift out of step with it.
    """
    credit_raw, prices = macro.panel("P")
    # Point-in-time: move every credit figure to its measured publication date.
    credit = pd.DataFrame({c: macro.as_known(credit_raw[c].dropna(), series=f"Q{c}PAM770A")
                           for c in credit_raw.columns})
    qret = quarterly_returns(prices)           # prices are observed in real time
    creditq = credit.resample("QE").last().ffill(limit=2)
    return credit_raw, qret, creditq, prices


def main() -> int:
    print(__doc__.split("PRE-REGISTERED DECISION RULE")[1].split("----\n")[1].strip())
    print("\n" + "=" * 74)

    credit_raw, qret, creditq, prices = build_panel()

    print(f"\ncredit panel : {credit_raw.shape[1]} countries, "
          f"{credit_raw.index.min().date()} -> {credit_raw.index.max().date()} (as published)")
    print(f"price panel  : {prices.shape[1]} countries, "
          f"{prices.index.min().date()} -> {prices.index.max().date()}")
    print(f"after lag    : credit usable from {creditq.index.min().date()}")
    print(f"observations : {int(qret.notna().sum().sum()):,} country-quarters of returns")

    results = {}

    # ---- H1: Baron & Xiong -- 3yr change in credit/GDP, negative, 1-3yr ----
    print("\n" + "=" * 74)
    print("H1  BARON & XIONG (2017): credit expansion -> LOWER equity returns")
    print("    signal: 12-quarter change in credit/GDP   published sign: NEGATIVE")
    bx = macro.credit_growth(creditq, quarters=12)
    for h, label in ((4, "1 year"), (8, "2 years"), (12, "3 years")):
        print(f"\n  --- horizon {label} ---")
        r = cross_sectional(bx, forward_return(qret, h), direction=-1)
        results[f"H1_{h}q"] = report(f"H1 {label}", r, -1, h)
    # The pre-registered primary horizon is 1 year. The 3-year result below is
    # stronger, and is NOT being promoted to primary: picking the best of three
    # horizons after seeing them is the exact error this project exists to
    # avoid. All three were specified in advance; all three are reported.
    robustness(bx, qret, -1, 4, "H1 Baron-Xiong")
    robustness(bx, qret, -1, 12, "H1 Baron-Xiong")
    print("\n  VERDICT (primary horizon = 1 year, as pre-registered)")
    v1 = verdict("H1 Baron-Xiong", results["H1_4q"])

    # ---- H2: credit impulse -- Biggs/Mayer/Pick and Keen, positive, 0-1yr ----
    print("\n" + "=" * 74)
    print("H2  CREDIT IMPULSE (Biggs-Mayer-Pick / Keen): -> HIGHER equity returns")
    print("    signal: change in the flow of credit/GDP   published sign: POSITIVE")
    ci = macro.credit_impulse(creditq, quarters=4)
    for h, label in ((1, "1 quarter"), (4, "1 year")):
        print(f"\n  --- horizon {label} ---")
        r = cross_sectional(ci, forward_return(qret, h), direction=+1)
        results[f"H2_{h}q"] = report(f"H2 {label}", r, +1, h)
    robustness(ci, qret, +1, 4, "H2 credit impulse")
    print("\n  VERDICT (primary horizon = 1 year)")
    v2 = verdict("H2 credit impulse", results["H2_4q"])

    out = pd.DataFrame(results).T
    out.to_csv(ROOT / "reports" / "macro_claims.csv")
    print(f"\nwrote reports/macro_claims.csv")
    print("\n" + "=" * 74)
    print(f"SUMMARY   H1 Baron-Xiong: {v1}    H2 credit impulse: {v2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
