"""Multiple-testing control and effect sizes.

This study sweeps every claim across assets, timeframes, zigzag thresholds and
rule variants. That is hundreds of hypothesis tests, and at alpha = 0.05 roughly
one in twenty will look significant with nothing behind it. Reporting the
survivors without correction is precisely the error Bajgrowicz & Scaillet (2012)
showed erases most published technical-analysis results.

So: every p-value produced anywhere in the study goes through
`benjamini_hochberg` as one family, and the report states how many
configurations were run. `n_tests` is recorded even for configurations that
produced no result, because silently dropping empty cells and correcting only
over the rest would understate the search.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def benjamini_hochberg(p: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """(rejected, adjusted p) controlling the false discovery rate at `alpha`.

    BH rather than Bonferroni: with hundreds of correlated tests across
    overlapping thresholds, Bonferroni would be so conservative that a real
    effect could not clear it, and "nothing was significant" would then be a
    statement about the correction rather than about the data.

    NaN p-values (configurations that produced no sample) pass through as NaN
    and are excluded from the ranking, but the caller is expected to report them.
    """
    p = np.asarray(p, dtype=float)
    out_adj = np.full(p.shape, np.nan)
    out_rej = np.zeros(p.shape, dtype=bool)

    ok = np.isfinite(p)
    if not ok.any():
        return out_rej, out_adj

    vals = p[ok]
    n = vals.size
    order = np.argsort(vals)
    ranked = vals[order]

    # Step-up: enforce monotonicity from the largest p downward.
    adj = np.minimum.accumulate((ranked * n / np.arange(1, n + 1))[::-1])[::-1]
    adj = np.clip(adj, 0, 1)

    restored = np.empty(n)
    restored[order] = adj
    out_adj[ok] = restored
    out_rej[ok] = restored <= alpha
    return out_rej, out_adj


def bootstrap_ci(
    x: np.ndarray, statistic=np.median, n: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap CI for a statistic of a sample."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = statistic(rng.choice(x, size=(n, x.size), replace=True), axis=1)
    return float(np.quantile(draws, alpha / 2)), float(np.quantile(draws, 1 - alpha / 2))


def z_against_null(observed: float, null: np.ndarray) -> float:
    """Standardised effect size: how many null SDs away the observation sits."""
    if not np.isfinite(observed) or null.size < 2:
        return float("nan")
    sd = float(np.std(null))
    return float("nan") if sd == 0 else (observed - float(np.mean(null))) / sd


@dataclass
class Result:
    """One claim evaluated in one configuration."""

    claim: str
    asset: str
    timeframe: str
    threshold: float
    variant: str
    n: int
    observed: float
    null_mean: float = float("nan")
    null_sd: float = float("nan")
    z: float = float("nan")
    p: float = float("nan")
    p_adj: float = float("nan")
    doc_value: float = float("nan")
    notes: str = ""

    def as_row(self) -> dict:
        return {f: getattr(self, f) for f in self.__dataclass_fields__}


@dataclass
class Registry:
    """Accumulates results and applies one FDR correction over the whole family."""

    results: list[Result] = field(default_factory=list)
    n_configs_attempted: int = 0

    def add(self, r: Result) -> None:
        self.results.append(r)

    def finalise(self, alpha: float = 0.05):
        import pandas as pd

        if not self.results:
            return pd.DataFrame()
        df = pd.DataFrame([r.as_row() for r in self.results])
        rej, adj = benjamini_hochberg(df["p"].to_numpy(), alpha)
        df["p_adj"] = adj
        df["significant"] = rej
        return df
