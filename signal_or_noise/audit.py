"""A harness for testing somebody else's published claim.

Named `audit` rather than `claims`: signal_or_noise.claims is the original
project's registry of Elliott Wave / Fibonacci assertions from the course
PDFs, and this module was briefly written over it. Different job, different
file. scripts/run_claims.py depends on that one.

Why this exists
---------------
This project's own signal research failed twice (FINDINGS.md). What survived
was the audit. Pointing that audit at published claims is the one setting where
"out of sample" is literally true: the hypothesis, its direction and its horizon
were fixed in print by someone else, on a sample ending before ours begins. We
cannot fit to it even by accident.

A claim is declared, not discovered. Each one states:

    source     who published it, where
    signal     how the predictor is computed
    direction  +1 or -1, the sign THEY claimed
    horizon    how far ahead THEY claimed it works
    split      the date their sample ended

and a decision rule fixed before any number is computed. The harness then tries
to break it. Everything it finds is reported, passes and failures alike.

The hard-won parts
------------------
Two bugs shipped in the first version of this code and both were silent -- the
output looked entirely reasonable while a false claim read as PASS:

1. `rank(pct=True) - 0.5` is not market-neutral. pandas' pct ranks average
   (n+1)/2n, leaving a constant net long worth about +2.6%/yr of equity beta.
2. Weights built as `-direction * rank` are long the losing side of a negative
   claim, inverting every verdict while the magnitudes stay plausible.

Hence `cross_sectional_weights` returns weights rather than a return, so tests
can assert on the book itself; and `verdict` takes the published direction as
an argument rather than inferring a sign from the data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

_RNG = np.random.default_rng(0)


@dataclass(frozen=True)
class Claim:
    """A published, pre-registered hypothesis. Declared before any test runs."""
    key: str
    source: str
    statement: str
    direction: int                 # +1 or -1, as published
    horizons: tuple[int, ...]      # in periods, as published
    primary: int                   # which horizon is primary -- fixed in advance
    split: str                     # date the authors' sample ended
    notes: str = ""

    def __post_init__(self) -> None:
        assert self.direction in (-1, 1), "direction must be the published sign"
        assert self.primary in self.horizons, "primary horizon must be pre-declared"

    def describe(self) -> str:
        return (f"{self.key}  {self.source}\n"
                f"    claim    : {self.statement}\n"
                f"    direction: {'POSITIVE' if self.direction > 0 else 'NEGATIVE'}"
                f"   horizons: {list(self.horizons)}  primary: {self.primary}\n"
                f"    their sample ends: {self.split}"
                + (f"\n    note     : {self.notes}" if self.notes else ""))


# --- inference ---------------------------------------------------------------

def lags_for(horizon: int) -> int:
    """Newey-West lag length for an overlapping `horizon`-period return.

    MUST be at least the horizon. Testing a 12-month forward return with 4 lags
    -- which this harness did at first -- leaves most of the induced
    autocorrelation uncorrected and inflates t. On the energy claim it was the
    difference between t 2.51 and t 1.95, i.e. between PASS and FAIL. The
    1.5x factor follows the usual rule of thumb for overlapping horizons.
    """
    return max(4, int(np.ceil(1.5 * horizon)))


def newey_west_t(x: pd.Series, lags: int = 4) -> tuple[float, float, int]:
    """(mean, t, n) with Newey-West standard errors.

    Overlapping k-period returns are autocorrelated by construction; an iid
    t-test on them overstates significance by roughly sqrt(k). Pass
    `lags=lags_for(horizon)` for any overlapping series -- the default of 4 is
    correct only for non-overlapping data.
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


def block_bootstrap_p(x: pd.Series, block: int = 8, n_boot: int = 2000) -> float:
    """Two-sided p for mean(x) != 0, resampling blocks to respect overlap.

    `block` must exceed the overlap or the resampling breaks the very
    dependence it exists to preserve. At a 12-month horizon the energy claim
    gave p 0.031 with 8-month blocks and 0.067 with 24-month ones; the second
    is the honest number. Use `block=lags_for(horizon)`.

    Reported next to the Newey-West t deliberately: the two disagreeing is
    itself a warning that the sample is too short for either to be trusted.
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
        starts = _RNG.integers(0, n - block + 1, n_blocks)
        stats[i] = np.concatenate([centred[s:s + block] for s in starts])[:n].mean()
    return float((np.abs(stats) >= abs(obs)).mean())


# --- portfolio construction ---------------------------------------------------

def forward_return(ret: pd.DataFrame | pd.Series, horizon: int):
    """Compounded return over the NEXT `horizon` periods, stamped at the period
    in which the position is taken. Shifted so no future data reaches a signal."""
    fwd = (1 + ret).rolling(horizon).apply(np.prod, raw=True) - 1
    return fwd.shift(-horizon)


def cross_sectional_weights(signal: pd.DataFrame, fwd: pd.DataFrame,
                            direction: int) -> pd.DataFrame:
    """Market-neutral weights: direction * demeaned rank, gross 1.0.

    DEMEAN, never `- 0.5`: see the module docstring. Expected return is
    proportional to direction * signal, so the weights carry `direction`
    directly and a true claim produces a positive return.
    """
    s = signal.reindex(fwd.index)
    valid = s.notna() & fwd.notna()
    rank = s.rank(axis=1, pct=True).where(valid)
    rank = rank.sub(rank.mean(axis=1), axis=0)
    return direction * rank.div(rank.abs().sum(axis=1), axis=0)


def cross_sectional(signal: pd.DataFrame, fwd: pd.DataFrame, direction: int) -> pd.Series:
    w = cross_sectional_weights(signal, fwd, direction)
    net = w.sum(axis=1)
    assert net.abs().max() < 1e-9, f"book is not market-neutral: net {net.abs().max():.2e}"
    return (w * fwd.where(w.notna())).sum(axis=1, min_count=1)


def timing(signal: pd.Series, fwd: pd.Series, direction: int,
           clip: float = 2.0) -> pd.Series:
    """Single-asset timing: position = direction * z(signal), expanding z-score.

    The z-score is EXPANDING, not full-sample: a full-sample mean and standard
    deviation are not knowable at the time and would leak the future into every
    position. Clipped so one outlier cannot dominate.
    """
    s = signal.reindex(fwd.index)
    mu = s.expanding(min_periods=36).mean()
    sd = s.expanding(min_periods=36).std()
    z = ((s - mu) / sd).clip(-clip, clip)
    return direction * z * fwd


# --- reporting ----------------------------------------------------------------

def summarise(r: pd.Series, horizon: int, periods_per_year: float,
              split: str, indent: str = "  ") -> dict:
    """Mean, annualised, bootstrap p, and the pre/post-publication split."""
    r = r.dropna()
    if r.empty:
        print(f"{indent}no overlapping data")
        return {}
    ann = lambda m: (1 + m) ** (periods_per_year / horizon) - 1
    pre, post = r.loc[:split].dropna(), r.loc[split:].dropna()
    L = lags_for(horizon)            # never the default 4 on overlapping data
    m, t, n = newey_west_t(r, lags=L)
    p = block_bootstrap_p(r, block=L)
    print(f"{indent}full     {n:4d} obs  {ann(m)*100:+6.2f}%/yr  t_NW {t:+5.2f}  boot p {p:.3f}")
    if len(pre) > 10:
        m1, t1, n1 = newey_west_t(pre, lags=L)
        print(f"{indent}<= {split[:4]}  {n1:4d} obs  {ann(m1)*100:+6.2f}%/yr  t_NW {t1:+5.2f}")
    if len(post) > 10:
        m2, t2, n2 = newey_west_t(post, lags=L)
        p2 = block_bootstrap_p(post, block=L)
        print(f"{indent}>  {split[:4]}  {n2:4d} obs  {ann(m2)*100:+6.2f}%/yr  t_NW {t2:+5.2f}  boot p {p2:.3f}")
        decay = (m2 / m) if m else float("nan")
        print(f"{indent}retention after their sample ends: {decay*100:5.1f}%")
        return {"mean": m, "t": t, "p": p, "post_mean": m2, "post_t": t2,
                "decay": decay, "n": n, "ann": ann(m), "post_ann": ann(m2)}
    return {"mean": m, "t": t, "p": p, "n": n, "ann": ann(m),
            "post_mean": float("nan"), "decay": float("nan")}


def verdict(claim: Claim, res: dict, indent: str = "  ") -> str:
    """The pre-registered four criteria. Identical for every claim, by design.

    1. the sign the authors published still holds on the full sample
    2. it is significant on the full sample
    3. the sign survives after their sample ends
    4. at least 40% of the effect survives -- McLean & Pontiff (2016) found
       published predictors lose about 58% post-publication, so 40% is the
       generous reading of "still there"
    """
    if not res:
        return "NO DATA"
    c1 = res["mean"] > 0
    c2 = res["p"] < 0.05
    c3 = res.get("post_mean", float("nan")) > 0
    c4 = res.get("decay", float("nan")) >= 0.40
    print(f"{indent}1. published sign holds         : {'PASS' if c1 else 'FAIL'}")
    print(f"{indent}2. full-sample p < 0.05         : {res['p']:.3f}  {'PASS' if c2 else 'FAIL'}")
    print(f"{indent}3. sign survives their sample   : {'PASS' if c3 else 'FAIL'}")
    d = res.get("decay", float("nan"))
    print(f"{indent}4. retains >= 40%               : {d*100:5.1f}%  {'PASS' if c4 else 'FAIL'}")
    v = "PASS" if all((c1, c2, c3, c4)) else ("PARTIAL" if c1 and c2 else "FAIL")
    print(f"{indent}=> {claim.key}: {v}")
    return v
