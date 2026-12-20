"""Layer 4: turning a set of directions into a set of sizes.

The gap this fills
------------------
The book sizes each name by its own signal strength and its own volatility, and
never looks at how the names move TOGETHER. FINDINGS.md measured the result: 25
crypto perpetuals correlating at +0.546 give an effective breadth of 1.77. The
book holds 25 positions and carries the risk of under two.

By the fundamental law, IR is proportional to IC times the square root of
breadth, so breadth is not a detail -- it is half the equation. Raising
effective breadth from 1.77 to 3 would be worth about 30% on the information
ratio with no change to the signal at all. That is the pre-registered reason for
this module, fixed before any result was computed.

Why shrinkage is mandatory, not optional
----------------------------------------
A sample covariance matrix over n assets has n(n+1)/2 free parameters. For 25
assets that is 325, estimated from a 90-day window of 25 series. The matrix is
near-singular, its smallest eigenvalues are mostly noise, and inverting it --
which is exactly what minimum-variance and risk-parity do -- amplifies that
noise enormously. An unshrunk optimiser reliably produces huge offsetting
positions in whichever pair of assets happened to look most correlated.

So `shrunk_covariance` implements Ledoit-Wolf shrinkage toward a
constant-correlation target, with the shrinkage intensity estimated from the
data rather than chosen. This is the difference between an optimiser and a
noise amplifier, and it is why "we added an optimiser and it got worse" is such
a common outcome.

What this module does NOT do
---------------------------
It takes the signal's DIRECTIONS as given and only chooses magnitudes. It does
not forecast returns; a mean-variance optimiser fed noisy return forecasts is
the single most reliable way to destroy a portfolio, and this project has no
return forecast it trusts (DSR 0.174).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def shrunk_covariance(returns: pd.DataFrame, min_periods: int = 60) -> pd.DataFrame:
    """Ledoit-Wolf shrinkage toward a constant-correlation target.

    Returns the shrunk covariance and uses an analytically estimated intensity.
    The target keeps each asset's own variance and replaces the correlation
    matrix with a single average correlation -- the right structure for assets
    that genuinely do share one dominant factor, as these do.
    """
    r = returns.dropna(axis=1, thresh=min_periods)
    r = r.dropna()
    n, p = r.shape
    if n < min_periods or p < 2:
        raise ValueError(f"need >= {min_periods} rows and 2 columns, got {n}x{p}")

    x = r.to_numpy(dtype=float)
    x = x - x.mean(axis=0)
    sample = (x.T @ x) / n

    sd = np.sqrt(np.diag(sample))
    outer = np.outer(sd, sd)
    corr = sample / outer
    np.fill_diagonal(corr, 1.0)
    # average off-diagonal correlation
    mask = ~np.eye(p, dtype=bool)
    rbar = corr[mask].mean()
    target = rbar * outer
    np.fill_diagonal(target, np.diag(sample))

    # pi: sum of asymptotic variances of the sample covariance entries
    x2 = x ** 2
    phi = (x2.T @ x2) / n - sample ** 2
    pi_hat = phi.sum()
    # gamma: misspecification of the target
    gamma_hat = float(((target - sample) ** 2).sum())
    # rho: covariance between target and sample estimation error. The
    # constant-correlation term is dropped here (Ledoit-Wolf's own simplification
    # retains only the diagonal part), which slightly understates rho and so
    # shrinks a little less than optimally -- conservative in the right direction.
    rho_hat = float(np.diag(phi).sum())

    kappa = (pi_hat - rho_hat) / gamma_hat if gamma_hat > 0 else 0.0
    intensity = float(np.clip(kappa / n, 0.0, 1.0))
    shrunk = intensity * target + (1.0 - intensity) * sample
    out = pd.DataFrame(shrunk, index=r.columns, columns=r.columns)
    out.attrs["shrinkage"] = intensity
    out.attrs["avg_corr"] = float(rbar)
    return out


def effective_bets(weights: pd.Series, cov: pd.DataFrame) -> float:
    """Meucci's (2009) effective number of bets: entropy over PRINCIPAL portfolios.

    The covariance is eigen-decomposed into uncorrelated principal portfolios,
    the book's variance is split across them, and the effective number of bets is
    exp(-sum p_i log p_i). It returns n for n uncorrelated equal positions and
    tends to 1 for a book that is really one bet wearing n names.

    WHY NOT 1/sum(p_i^2) OVER THE ASSETS. That was the first implementation here
    and it is a concentration measure, not a diversification one: when risk
    contributions are equal it returns n no matter how correlated the assets
    are. It scored a 25-name crypto book at 16.0 "bets" while the correlation
    structure of the same book gives 1.77 (FINDINGS.md s.2), and it flattered
    risk parity by construction, since equalising contributions is exactly what
    risk parity does. Asset-level contributions cannot see correlation; only a
    decomposition into uncorrelated components can.
    """
    w = weights.reindex(cov.index).fillna(0.0).to_numpy(dtype=float)
    if not np.any(w):
        return 0.0
    c = cov.to_numpy(dtype=float)
    total = float(w @ c @ w)
    if total <= 0:
        return 0.0
    vals, vecs = np.linalg.eigh(c)
    keep = vals > max(1e-16, vals.max() * 1e-12)
    vals, vecs = vals[keep], vecs[:, keep]
    # variance of the book carried by each uncorrelated principal portfolio
    proj = vecs.T @ w
    contrib = (proj ** 2) * vals
    tot = contrib.sum()
    if tot <= 0:
        return 0.0
    p_i = contrib / tot
    p_i = p_i[p_i > 0]
    return float(np.exp(-np.sum(p_i * np.log(p_i)))) if p_i.size else 0.0


def avg_correlation_bets(cov: pd.DataFrame) -> float:
    """n / (1 + (n-1) * rho_bar): the simple breadth figure used in FINDINGS.md.

    Reported alongside the entropy measure because the two answer slightly
    different questions and quoting one as if it were the other is how the first
    version of this module went wrong.
    """
    sd = np.sqrt(np.diag(cov.to_numpy(dtype=float)))
    if np.any(sd <= 0):
        return float("nan")
    corr = cov.to_numpy(dtype=float) / np.outer(sd, sd)
    n = corr.shape[0]
    if n < 2:
        return float(n)
    mask = ~np.eye(n, dtype=bool)
    rho = float(corr[mask].mean())
    denom = 1.0 + (n - 1) * rho
    return float(n / denom) if denom > 0 else float("nan")


def inverse_vol(signs: pd.Series, cov: pd.DataFrame) -> pd.Series:
    """Size inversely to each asset's own volatility. Ignores correlation.

    This is effectively what the current book does, and is included as the
    baseline the correlation-aware methods must beat.
    """
    sd = pd.Series(np.sqrt(np.diag(cov.to_numpy())), index=cov.index)
    w = signs.reindex(cov.index).fillna(0.0) / sd.replace(0.0, np.nan)
    return _normalise(w)


def equal_risk_contribution(signs: pd.Series, cov: pd.DataFrame,
                            iters: int = 500, tol: float = 1e-10) -> pd.Series:
    """Risk parity: every position contributes the same share of variance.

    Correlation-aware, and needs no return forecast -- which is the point. Two
    assets that move together get less between them than two that do not, and
    the current book has no way to express that.

    Solved by the standard fixed-point iteration on the signed book rather than
    by a general optimiser, so it cannot wander into a corner solution.
    """
    s = signs.reindex(cov.index).fillna(0.0)
    active = s[s != 0].index
    if len(active) < 2:
        return _normalise(s)
    c = cov.loc[active, active].to_numpy(dtype=float)
    sgn = s.loc[active].to_numpy(dtype=float)
    sgn = np.sign(sgn)
    x = 1.0 / np.sqrt(np.diag(c))
    x = x / x.sum()
    for _ in range(iters):
        signed = x * sgn
        mrc = c @ signed                      # marginal risk contribution
        rc = signed * mrc
        var = float(signed @ c @ signed)
        if var <= 0:
            break
        target = var / len(active)
        step = np.where(np.abs(rc) > 1e-30, target / np.where(rc == 0, 1e-30, rc), 1.0)
        x_new = x * np.clip(np.abs(step), 0.5, 2.0) ** 0.5
        x_new = np.maximum(x_new, 1e-12)
        x_new = x_new / x_new.sum()
        if np.max(np.abs(x_new - x)) < tol:
            x = x_new
            break
        x = x_new
    out = pd.Series(0.0, index=cov.index)
    out.loc[active] = x * sgn
    return _normalise(out)


def min_variance(signs: pd.Series, cov: pd.DataFrame, bound: float = 5.0) -> pd.Series:
    """Minimise variance subject to holding the signal's directions.

    Included because it is the textbook answer and because it shows what
    inverting a covariance matrix does: even shrunk, it concentrates. `bound`
    caps any single weight at a multiple of equal weight, which is the honest
    admission that this needs a constraint to be usable at all.
    """
    s = signs.reindex(cov.index).fillna(0.0)
    active = s[s != 0].index
    if len(active) < 2:
        return _normalise(s)
    c = cov.loc[active, active].to_numpy(dtype=float)
    sgn = np.sign(s.loc[active].to_numpy(dtype=float))
    # D C D with D = diag(sign) turns the signed problem into a long-only one
    d = np.diag(sgn)
    cc = d @ c @ d
    try:
        inv_one = np.linalg.solve(cc, np.ones(len(active)))
    except np.linalg.LinAlgError:
        return inverse_vol(signs, cov)
    w = inv_one / inv_one.sum()
    cap = bound / len(active)
    w = np.clip(w, -cap, cap)
    out = pd.Series(0.0, index=cov.index)
    out.loc[active] = w * sgn
    return _normalise(out)


def _normalise(w: pd.Series, gross: float = 1.0) -> pd.Series:
    """Scale to a fixed gross exposure so methods are compared at equal risk
    budget, not at whatever leverage each happens to imply."""
    w = w.fillna(0.0)
    total = w.abs().sum()
    return w * (gross / total) if total > 0 else w


METHODS = {
    "inverse_vol": inverse_vol,
    "risk_parity": equal_risk_contribution,
    "min_variance": min_variance,
}
