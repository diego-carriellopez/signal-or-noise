"""Can this track record be known to work?

The product. Not "does your strategy work" -- that question usually has no
answer, which is what sections 4-14 of FINDINGS cost us to learn. This asks
the question that always has an answer and that almost nobody asks first:

    given the length of the record, the size of the claim, and how many
    variants were tried, could this track record have distinguished the
    claimed edge from luck AT ALL?

It is arithmetic on sample size, not an opinion about the strategy, and not a
backtest. A manager cannot argue with it by describing their process, and a
counterparty cannot argue with it by disagreeing about markets. Every input is
something a manager can supply in an email, and every one of them makes the
answer *better* for the manager when supplied honestly -- the failure mode is
refusing to say how many variants were tried, which is itself the finding.

Two tiers:

  Tier 1 -- three numbers. years, claimed annual Sharpe, variants tried.
            Gives the detection floor, the selection benchmark, the haircut
            and the verdict. This is the whole product for a first meeting.

  Tier 2 -- add the monthly returns. Gives the real skew/kurtosis for the
            deflated Sharpe instead of the normal assumption, and the
            autocorrelation check that catches smoothed marks.

Conventions, stated because mixing them is how this goes wrong (FINDINGS 15):

  * Sharpe ratios are ANNUALISED on the way in and on the way out. Internally
    everything is per-period. The annualisation factor cancels in the test
    statistic and mixing the two produces a wrong answer that looks plausible.
  * `two_sided` defaults to True, matching FINDINGS 6 and 11. The deflated
    Sharpe is conventionally ONE-sided, because its alternative is directional
    ("the true Sharpe exceeds the selection benchmark"). Both are offered and
    both are labelled. The difference is ~30% on every years figure.
  * Power defaults to 0.80, the usual standard for designing a study. The 50%
    figure is a coin flip and should never be described as what a test can
    "reliably" see.

References
----------
Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio".
Harvey & Liu (2015), "Backtesting", for the multiple-testing haircut.
Lo (2002), "The Statistics of Sharpe Ratios", for autocorrelation.
Getmansky, Lo & Makarov (2004), for return smoothing in illiquid funds.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
from scipy import stats

from .evaluate import expected_max_sharpe

__all__ = [
    "TrackRecord", "Assessment", "REFERENCE",
    "selection_benchmark", "minimum_detectable_sharpe", "years_to_confirm",
    "deflated_sharpe_from_moments", "bonferroni_haircut",
    "autocorrelation_inflation", "assess",
]

# Real annualised Sharpe ratios, for scale. These are not a test -- they are
# the answer to "is the claim in the range things actually achieve?", which is
# a different and weaker question than significance, but it is the one that
# catches an arithmetic detachment before anyone looks at the statistics.
REFERENCE: dict[str, float] = {
    "SPY buy & hold, 2006-2026 (measured here)": 0.66,
    "60/40 SPY/IEF, 2006-2026 (measured here)": 0.75,
    "a good discretionary macro fund, sustained": 0.8,
    "a strong systematic equity fund, sustained": 1.2,
    "Virtu, market making, at its peak": 50.0,
    "Renaissance Medallion, reported, net": 2.5,
}


@dataclass(frozen=True)
class TrackRecord:
    """What a manager can supply in an email."""

    name: str
    years: float
    sharpe: float                      # annualised, as claimed
    n_trials: int = 1                  # variants tried before showing you this
    periods_per_year: float = 12.0     # 12 monthly, 252 daily, 52 weekly
    skew: float = 0.0                  # tier 2: from the returns
    kurtosis: float = 3.0              # tier 2: NON-excess (3.0 = normal)
    autocorr: float = 0.0              # tier 2: lag-1, on the reported returns
    note: str = ""

    @property
    def n_obs(self) -> float:
        return self.years * self.periods_per_year

    def __post_init__(self) -> None:
        if self.years <= 0:
            raise ValueError("years must be positive")
        if self.periods_per_year <= 0:
            raise ValueError("periods_per_year must be positive")
        if self.n_trials < 1:
            raise ValueError("n_trials must be at least 1")
        if not -1.0 < self.autocorr < 1.0:
            raise ValueError("autocorr must be in (-1, 1)")


def _z(alpha: float, two_sided: bool) -> float:
    return float(stats.norm.ppf(1.0 - (alpha / 2.0 if two_sided else alpha)))


def selection_benchmark(n_trials: int, n_obs: float,
                        periods_per_year: float = 12.0) -> float:
    """The annualised Sharpe you expect from the BEST of `n_trials` null tries.

    This is the bar, not zero. Search hard enough and a Sharpe of 1 is the
    expected outcome of luck. A claim below this number is not evidence of an
    edge even when its own t-statistic looks fine, because the t-statistic
    does not know how many siblings it beat to reach your desk.
    """
    if n_obs < 2:
        return float("nan")
    sr0_pp = expected_max_sharpe(int(n_trials), 1.0 / n_obs)
    return float(sr0_pp * np.sqrt(periods_per_year))


def minimum_detectable_sharpe(years: float, n_trials: int = 1,
                              periods_per_year: float = 12.0,
                              power: float = 0.80, alpha: float = 0.05,
                              two_sided: bool = True) -> float:
    """The smallest annual Sharpe this record could have distinguished from luck.

    The single most useful number in the product. If the claimed Sharpe is
    BELOW this, the record cannot support the claim no matter how good the
    strategy is -- not "the strategy is bad", but "this evidence cannot speak
    to it". Managers routinely claim Sharpes beneath their own detection floor.
    """
    n = years * periods_per_year
    if n < 2:
        return float("nan")
    sr0_pp = expected_max_sharpe(int(n_trials), 1.0 / n)
    need_pp = sr0_pp + (_z(alpha, two_sided) + stats.norm.ppf(power)) / np.sqrt(n - 1)
    return float(need_pp * np.sqrt(periods_per_year))


def breaking_trial_count(years: float, sharpe: float,
                         periods_per_year: float = 12.0,
                         power: float = 0.80, alpha: float = 0.05,
                         two_sided: bool = True,
                         limit: int = 10 ** 7) -> int | None:
    """How many trials it takes for this record to stop clearing its floor.

    The trial count is the one input a client supplies and nobody can check,
    and every other number in the report scales with it. So rather than
    arguing about it, report how much the verdict can take: a record that
    survives a thousand trials is a different object from one that fails at
    three, and the two look identical when both are audited at one.

    Returns the smallest `n_trials` whose detection floor exceeds `sharpe`, or
    None if the record already fails at a single trial -- there is nothing to
    break. `limit` caps the search; a record that still clears the floor there
    returns `limit` rather than running forever.
    """
    def floor(n: int) -> float:
        return minimum_detectable_sharpe(years, n, periods_per_year,
                                         power, alpha, two_sided)

    if not np.isfinite(sharpe) or floor(1) > sharpe:
        return None                      # already below the bar at one trial
    lo, hi = 1, 2
    while floor(hi) <= sharpe:
        lo, hi = hi, hi * 2
        if hi > limit:
            return limit
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if floor(mid) > sharpe:
            hi = mid
        else:
            lo = mid
    return hi


def years_to_confirm(sharpe: float, n_trials: int = 1,
                     periods_per_year: float = 12.0, power: float = 0.80,
                     alpha: float = 0.05, two_sided: bool = True) -> float:
    """Years of history needed before a Sharpe of `sharpe` becomes knowable.

    The inverse of the detection floor, and the number that sets a review
    date. Solved numerically because the selection benchmark itself depends on
    the sample length -- with many trials, waiting raises the bar you must
    clear as well as your power to clear it.
    """
    if sharpe <= 0:
        return float("inf")
    def short(years: float) -> bool:
        """True when `years` is still too little history to detect `sharpe`.

        NaN counts as too short. Below two observations the floor is undefined,
        and treating that as 'detectable' inverts the bisection -- it walks the
        bracket down to zero and reports that any claim confirms instantly.
        """
        f = minimum_detectable_sharpe(years, n_trials, periods_per_year,
                                      power, alpha, two_sided)
        return not (f <= sharpe)

    lo, hi = 2.5 / periods_per_year, 1e4
    if short(hi):
        return float("inf")       # the bar outruns the evidence forever
    if not short(lo):
        return float(lo)
    for _ in range(200):          # bisection; the floor is monotone in years
        mid = np.sqrt(lo * hi)
        if short(mid):
            lo = mid
        else:
            hi = mid
    return float(hi)


def deflated_sharpe_from_moments(sharpe: float, years: float, n_trials: int = 1,
                                 periods_per_year: float = 12.0,
                                 skew: float = 0.0, kurtosis: float = 3.0
                                 ) -> dict:
    """Deflated Sharpe from summary numbers, no returns series required.

    Same statistic as `evaluate.deflated_sharpe`, which needs the raw returns.
    This version takes the moments directly so it works from an email, and
    falls back to the normal assumption (skew 0, kurtosis 3) when they are not
    supplied -- which is OPTIMISTIC: real strategy returns are usually left
    skewed and fat tailed, and both reduce the deflated Sharpe.
    """
    n = years * periods_per_year
    if n < 20:
        return {"dsr": float("nan"), "reason": "fewer than 20 observations"}
    sr_pp = sharpe / np.sqrt(periods_per_year)
    sr0_pp = expected_max_sharpe(int(n_trials), 1.0 / n)
    denom = 1.0 - skew * sr_pp + ((kurtosis - 1.0) / 4.0) * sr_pp**2
    if denom <= 0:
        return {"dsr": float("nan"), "reason": "degenerate higher moments"}
    z = (sr_pp - sr0_pp) * np.sqrt(n - 1) / np.sqrt(denom)
    return {
        "dsr": float(stats.norm.cdf(z)),
        "z": float(z),
        "sr0": float(sr0_pp * np.sqrt(periods_per_year)),
        "n_obs": float(n),
        "assumed_normal": skew == 0.0 and kurtosis == 3.0,
    }


def bonferroni_haircut(sharpe: float, years: float, n_trials: int = 1,
                       periods_per_year: float = 12.0) -> dict:
    """What the claimed Sharpe shrinks to once the search is priced in.

    Harvey & Liu (2015). Take the observed t, convert to a p-value, multiply
    by the number of trials, convert back. The ratio of the adjusted Sharpe to
    the claimed one is the haircut -- the fraction of the claim that survives
    knowing how many attempts produced it. A 60-70% haircut is ordinary.
    """
    n = years * periods_per_year
    t = sharpe / np.sqrt(periods_per_year) * np.sqrt(n)
    if t <= 0:
        return {"sharpe_adj": 0.0, "haircut": 1.0, "t": float(t), "t_adj": 0.0}
    p = 2.0 * (1.0 - stats.norm.cdf(t))
    p_adj = min(1.0, p * max(1, int(n_trials)))
    # p_adj == 1 means the adjusted t is 0: nothing survives.
    t_adj = 0.0 if p_adj >= 1.0 else float(stats.norm.ppf(1.0 - p_adj / 2.0))
    sharpe_adj = sharpe * t_adj / t
    return {
        "sharpe_adj": float(sharpe_adj),
        "haircut": float(1.0 - sharpe_adj / sharpe),
        "t": float(t), "t_adj": t_adj, "p": float(p), "p_adj": float(p_adj),
    }


def autocorrelation_inflation(autocorr: float, periods_per_year: float = 12.0
                              ) -> dict:
    """How much naive annualisation overstates Sharpe when returns are smoothed.

    Lo (2002). Multiplying a monthly Sharpe by sqrt(12) assumes independence.
    Positively autocorrelated returns -- stale marks, illiquid holdings,
    month-end smoothing -- break that assumption in the manager's favour.
    Exact here for an AR(1); for real data pass the measured lag-1.

    An autocorrelation of 0.3, unremarkable in credit or property, inflates
    the reported monthly-to-annual Sharpe by about 32%.
    """
    q = int(round(periods_per_year))
    if q < 2:
        return {"inflation": 1.0, "autocorr": float(autocorr)}
    rho = float(autocorr)
    k = np.arange(1, q)
    var_ratio = q + 2.0 * np.sum((q - k) * rho**k)
    if var_ratio <= 0:
        return {"inflation": float("nan"), "autocorr": rho}
    inflation = float(np.sqrt(var_ratio / q))
    return {
        "inflation": inflation,
        "autocorr": rho,
        "naive_factor": float(np.sqrt(q)),
        "correct_factor": float(q / np.sqrt(var_ratio)),
    }


@dataclass
class Assessment:
    record: TrackRecord
    mde: float
    mde_one_sided: float
    benchmark: float
    dsr: dict
    haircut: dict
    smoothing: dict
    years_needed: float
    years_short: float
    sharpe_corrected: float
    verdict: str
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["record"] = asdict(self.record)
        return d


def assess(rec: TrackRecord, power: float = 0.80, alpha: float = 0.05,
           two_sided: bool = True) -> Assessment:
    """The whole product, on one track record."""
    smoothing = autocorrelation_inflation(rec.autocorr, rec.periods_per_year)
    # Everything downstream uses the de-smoothed Sharpe: if the marks are
    # stale, the claim was never the number the manager quoted.
    sr = rec.sharpe / smoothing["inflation"] if np.isfinite(
        smoothing["inflation"]) and smoothing["inflation"] > 0 else rec.sharpe

    mde = minimum_detectable_sharpe(rec.years, rec.n_trials,
                                    rec.periods_per_year, power, alpha, True)
    mde1 = minimum_detectable_sharpe(rec.years, rec.n_trials,
                                     rec.periods_per_year, power, alpha, False)
    bench = selection_benchmark(rec.n_trials, rec.n_obs, rec.periods_per_year)
    dsr = deflated_sharpe_from_moments(sr, rec.years, rec.n_trials,
                                       rec.periods_per_year, rec.skew,
                                       rec.kurtosis)
    hc = bonferroni_haircut(sr, rec.years, rec.n_trials, rec.periods_per_year)
    need = years_to_confirm(sr, rec.n_trials, rec.periods_per_year,
                            power, alpha, two_sided)

    floor = mde if two_sided else mde1
    reasons: list[str] = []
    if smoothing["inflation"] > 1.05:
        reasons.append(
            f"lag-1 autocorrelation of {rec.autocorr:.2f} inflates the reported "
            f"Sharpe by {(smoothing['inflation']-1)*100:.0f}%; "
            f"{rec.sharpe:.2f} is really {sr:.2f}")
    if sr < bench:
        reasons.append(
            f"below the selection benchmark: the best of {rec.n_trials} null "
            f"variants would be expected to score {bench:.2f}")
    if sr < floor:
        reasons.append(
            f"below its own detection floor of {floor:.2f} at {power:.0%} power "
            f"-- this record could not have distinguished the claim from luck")
    if np.isfinite(need) and need > rec.years:
        reasons.append(
            f"needs {need:.1f} years at the claimed size; has {rec.years:.1f}")
    if np.isfinite(dsr.get("dsr", float("nan"))) and dsr["dsr"] < 0.95:
        reasons.append(f"deflated Sharpe {dsr['dsr']:.3f}, below 0.95")
    if hc["haircut"] > 0.5:
        reasons.append(
            f"{hc['haircut']:.0%} of the claim is haircut by the search: "
            f"{sr:.2f} becomes {hc['sharpe_adj']:.2f}")

    if sr > max(REFERENCE.values()):
        verdict = "IMPLAUSIBLE"
        reasons.insert(0, f"a Sharpe of {sr:.2f} exceeds every reference point "
                          f"we have, including market making at its peak")
    elif not np.isfinite(dsr.get("dsr", float("nan"))):
        verdict = "INSUFFICIENT DATA"
    elif sr < floor:
        verdict = "NOT ESTABLISHED"
    elif dsr["dsr"] >= 0.95:
        verdict = "ESTABLISHED"
    else:
        verdict = "NOT ESTABLISHED"

    if verdict == "ESTABLISHED" and not reasons:
        reasons.append(
            f"clears the {bench:.2f} selection benchmark and the {floor:.2f} "
            f"detection floor, with deflated Sharpe {dsr['dsr']:.3f}")

    return Assessment(
        record=rec, mde=mde, mde_one_sided=mde1, benchmark=bench, dsr=dsr,
        haircut=hc, smoothing=smoothing, years_needed=need,
        years_short=float(need - rec.years) if np.isfinite(need) else float("inf"),
        sharpe_corrected=float(sr), verdict=verdict, reasons=reasons,
    )


# --- how many trials a correlated search really spent -----------------------
#
# `selection_benchmark` assumes n INDEPENDENT trials. A breeding process does
# not supply those: a child differing from its parent by one lookback is very
# nearly the same trial. Correcting by the raw count over-corrects and throws
# away real findings; not correcting at all under-corrects catastrophically.
#
# The effective number of independent tests among correlated tests is a solved
# problem in statistical genetics, where the same thing happens with linked
# markers. Li & Ji (2005) take the eigenvalues of the correlation matrix and
# count each one as its integer part plus its fractional part:
#
#     M_eff = sum_i [ I(|lambda_i| >= 1) + (|lambda_i| - floor(|lambda_i|)) ]
#
# which is M when the tests are independent (every eigenvalue is 1) and 1 when
# they are identical (one eigenvalue is M, the rest are 0). Cheverud (2001) and
# Nyholt (2004) use the variance of the eigenvalues instead; it is kept here as
# a cross-check because it is the more widely cited and the less well behaved.

def effective_trials(returns: "pd.DataFrame", method: str = "li-ji") -> float:
    """Effective number of independent strategies among correlated ones.

    `returns` is one column per candidate. Columns with no variance are
    dropped: a flat strategy can never be the maximum, so it is not a trial
    the selection benchmark has to price.
    """
    import pandas as pd  # local: verify.py is otherwise numpy-only

    df = pd.DataFrame(returns).replace([np.inf, -np.inf], np.nan)
    df = df.loc[:, df.std(skipna=True) > 0].dropna(how="all")
    m = df.shape[1]
    if m <= 1:
        return float(m)

    c = df.corr(min_periods=10).to_numpy()
    c = np.nan_to_num(c, nan=0.0)
    np.fill_diagonal(c, 1.0)
    c = (c + c.T) / 2.0                      # symmetry, against FP drift
    lam = np.abs(np.linalg.eigvalsh(c))

    if method == "li-ji":
        eff = float(np.sum((lam >= 1.0) + (lam - np.floor(lam))))
    elif method == "cheverud":
        eff = float(1.0 + (m - 1.0) * (1.0 - np.var(lam) / m))
    else:
        raise ValueError(f"unknown method {method!r}")
    # Never claim more independence than there are strategies, nor less than one.
    return float(min(max(eff, 1.0), float(m)))


def priced_sharpe(returns: "pd.DataFrame", column: str | None = None,
                  periods_per_year: float = 365.0,
                  method: str = "li-ji") -> dict:
    """Score one candidate against the search that produced it.

    The point is the `n_trials` it passes down: not 1 (which prices no search
    at all) and not the raw population size (which prices a search nobody ran,
    because the population is not independent), but the effective count from
    the correlation structure of the candidates themselves.

    This is for *reporting* a result, which is the job it does well. It was
    also tried as the evolutionary engine's fitness function and made the
    search measurably worse (-0.09 Sharpe out of sample over 24 paired seeds,
    t = -3.1); `evolve.EvolveConfig(fitness="priced")` still reproduces that.
    See `local_crowding` for why, and FINDINGS 20 for the numbers.
    """
    import pandas as pd

    df = pd.DataFrame(returns)
    col = column if column is not None else df.columns[0]
    r = df[col].replace([np.inf, -np.inf], np.nan).dropna()
    n = int(r.size)
    if n < 3 or float(r.std()) == 0.0:
        return {"sharpe": 0.0, "n_obs": n, "n_trials": 1.0,
                "benchmark": 0.0, "excess": 0.0, "floor": float("nan")}

    sr = float(r.mean() / r.std() * np.sqrt(periods_per_year))
    eff = effective_trials(df, method=method)
    bench = selection_benchmark(max(int(round(eff)), 1), n, periods_per_year)
    floor = minimum_detectable_sharpe(n / periods_per_year,
                                      max(int(round(eff)), 1), periods_per_year)
    return {"sharpe": sr, "n_obs": n, "n_trials": eff,
            "benchmark": bench, "excess": sr - bench, "floor": floor}


def local_crowding(returns: "pd.DataFrame") -> "pd.Series":
    """How many of the evaluated candidates probe the same bet as each one.

    `effective_trials` prices the search as a whole, which is the right number
    for judging a finished result and the wrong one for steering a search: it
    is the same for every candidate, and a constant subtracted from every
    score changes no ranking at all. Measured, a uniform deflation selects
    exactly the same agents as raw Sharpe -- see FINDINGS 20.

    What differs per candidate is how crowded its own neighbourhood is. A
    genome that is a near-clone of fifty already-evaluated genomes has, in
    effect, had fifty attempts at looking good; one that is uncorrelated with
    everything has had one. The sum of squared correlations is the standard
    estimator of that local multiplicity, and it is the per-candidate analogue
    of the eigenvalue count -- for an orthogonal set the two agree, since the
    squared correlations then sum to 1 for each column.

    Charging a candidate for that multiplicity is a real selection pressure,
    and a harmful one: measured over 24 paired seeds it cost 0.09 Sharpe out
    of sample (t = -3.1). Penalising crowding pushes a search toward isolated
    genomes, and a genome is isolated because it is idiosyncratic -- which is
    what fitting noise looks like. So the same correlation matrix answers two
    questions with opposite signs. When PRICING a finished result, correlated
    candidates are redundant and shrink the trial count. When SELECTING during
    a search, they are corroborating: a candidate whose neighbours also score
    well is on a plateau rather than a spike. Nothing in the multiple-testing
    literature is wrong here; wiring a correction built for the first question
    into the second is.
    """
    import pandas as pd

    df = pd.DataFrame(returns).replace([np.inf, -np.inf], np.nan)
    keep = df.columns[df.std(skipna=True) > 0]
    if len(keep) == 0:
        return pd.Series(dtype=float)
    c = df[keep].corr(min_periods=10).fillna(0.0)
    return (c ** 2).sum(axis=1).clip(lower=1.0)
