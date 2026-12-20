"""Pre-registered claim registry: the specific assertions the PDFs make.

Each claim names the document sentence it tests, the statistic that would settle
it, and the value the document asserts -- all fixed here before any result is
looked at, so the analysis cannot drift toward whatever happens to come out
significant.

A claim is only counted as supported if the observed statistic is both (a) in the
direction the document claims and (b) distinguishable from the surrogate null
after FDR correction. Point (b) is what stops "retracements cluster near 0.618"
from being reported as a finding when a ZigZag produces that clustering on pure
noise.

Two statistics recur and are worth distinguishing:

    *level* statistics    Where does the distribution sit (median W2 depth)?
                          Tests "wave 2 typically retraces to 0.6-0.7".

    *clustering* statistic Mean distance from each ratio to its nearest Fibonacci
                          level. Tests the much stronger claim that prices
                          respect *those particular numbers*. This is the
                          Batchelor & Ramyar test, and it is the one the
                          documents' whole method depends on.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from . import fib, pivots, surrogates as sg, waves
from .stats import Result, z_against_null


@dataclass(frozen=True)
class Claim:
    key: str
    source: str        # where in the PDFs it is asserted
    text: str          # what it asserts
    doc_value: float   # the number the document gives, nan if qualitative
    statistic: Callable[[pd.DataFrame, float, str], float]
    needs_null: bool = True
    higher_supports_doc: bool | None = None


def _impulses(frame: pd.DataFrame, pct: float, variant: str) -> pd.DataFrame:
    piv = pivots.zigzag(frame["high"].to_numpy(), frame["low"].to_numpy(), pct)
    return waves.impulses_frame(waves.find_impulses(piv, variant))


def _corrections(frame: pd.DataFrame, pct: float) -> pd.DataFrame:
    piv = pivots.zigzag(frame["high"].to_numpy(), frame["low"].to_numpy(), pct)
    return waves.corrections_frame(waves.find_corrections(piv))


def _safe(series: pd.Series, fn) -> float:
    s = series[np.isfinite(series)] if len(series) else series
    return float(fn(s)) if len(s) else float("nan")


# --- statistics -------------------------------------------------------------

def s_w2_median(frame, pct, variant):
    f = _impulses(frame, pct, variant)
    return _safe(f["w2_retrace"], np.median) if len(f) else float("nan")


def s_w3_median_ext(frame, pct, variant):
    f = _impulses(frame, pct, variant)
    return _safe(f["w3_ext"], np.median) if len(f) else float("nan")


def s_w3_reaches_1x(frame, pct, variant):
    f = _impulses(frame, pct, variant)
    return float((f["w3_ext"] >= 1.0).mean()) if len(f) else float("nan")


def s_w3_shortest_rate(frame, pct, variant):
    f = _impulses(frame, pct, variant)
    return float(f["w3_is_shortest"].mean()) if len(f) else float("nan")


def s_w4_overlap_rate(frame, pct, variant):
    f = _impulses(frame, pct, variant)
    return float(f["w4_overlaps_w1"].mean()) if len(f) else float("nan")


def s_alternation_corr(frame, pct, variant):
    """Doc 1's alternation guideline: shallow W2 implies deep W4 and vice versa.
    Stated as a negative correlation between the two retracement depths."""
    f = _impulses(frame, pct, variant)
    if len(f) < 10:
        return float("nan")
    a, b = f["w2_retrace"], f["w4_retrace"]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def _clustering(values: np.ndarray, levels: np.ndarray) -> float:
    """Mean distance to the nearest level. Lower = tighter clustering.

    Meaningless in isolation -- a dense grid makes anything look close -- so this
    is only ever reported against the surrogate distribution of the same
    quantity, computed with the identical level grid.
    """
    d = fib.distance_to_grid(values, levels)
    d = d[np.isfinite(d)]
    return float(np.mean(d)) if d.size else float("nan")


def s_fib_clustering_true(frame, pct, variant):
    f = _impulses(frame, pct, variant)
    if not len(f):
        return float("nan")
    vals = np.concatenate([f["w2_retrace"].to_numpy(), f["w4_retrace"].to_numpy()])
    return _clustering(vals, fib.LEVELS_TRUE)


def s_fib_clustering_doc(frame, pct, variant):
    """Same test against the documents' *rounded* levels (0.2/0.3/0.6/0.7/0.89).
    If rounding mattered, this and the true-level version would diverge."""
    f = _impulses(frame, pct, variant)
    if not len(f):
        return float("nan")
    vals = np.concatenate([f["w2_retrace"].to_numpy(), f["w4_retrace"].to_numpy()])
    return _clustering(vals, fib.LEVELS_DOC)


def s_c_ext_median(frame, pct, variant):
    c = _corrections(frame, pct)
    return _safe(c["c_ext"], np.median) if len(c) else float("nan")


def s_doc_unclassified_rate(frame, pct, variant):
    """Doc 1 asserts every correction is a zigzag or a flat. How many of its own
    scheme's cases fall in neither bucket?"""
    c = _corrections(frame, pct)
    return float((c["class_doc"] == "unclassified").mean()) if len(c) else float("nan")


def s_classification_agreement(frame, pct, variant):
    """Fraction of corrections where doc 1's B-depth rule and the classical
    structural rule give the same label (counting only cases both classify)."""
    c = _corrections(frame, pct)
    if not len(c):
        return float("nan")
    both = c[(c["class_doc"] != "unclassified") & (c["class_classic"] != "unclassified")]
    return float((both["class_doc"] == both["class_classic"]).mean()) if len(both) else float("nan")


CLAIMS: tuple[Claim, ...] = (
    Claim("C1_w2_depth", "doc1 'grammaire du marché' table",
          "Wave 2 retraces 0.2-0.89 of wave 1, typically 0.6-0.7",
          0.65, s_w2_median),
    Claim("C2a_w3_median", "doc1 rule 2",
          "Wave 3's classic and favourite target is the 1.23 extension",
          1.23, s_w3_median_ext),
    Claim("C2b_w3_gate", "doc1 rule 2",
          "Wave 3 must reach the 1.0 extension or the count is void",
          1.0, s_w3_reaches_1x),
    Claim("C3_w3_shortest", "doc1 rule 2",
          "Wave 3 is never the shortest impulse wave",
          0.0, s_w3_shortest_rate),
    Claim("C4_alternation", "doc1 'les impulsions'",
          "Alternation: shallow wave 2 implies deep wave 4 (negative correlation)",
          float("nan"), s_alternation_corr, higher_supports_doc=False),
    Claim("C5_w4_overlap", "doc1 rule 3 'la nuance du terrain'",
          "Wave 4 biting into wave 1's territory is common in crypto",
          float("nan"), s_w4_overlap_rate),
    Claim("C6a_fib_clustering", "doc1 passim; doc2 §8",
          "Retracements respect Fibonacci levels (the method's foundation)",
          float("nan"), s_fib_clustering_true, higher_supports_doc=False),
    Claim("C6b_fib_clustering_doc_levels", "doc1 tables",
          "Same, against the documents' rounded levels",
          float("nan"), s_fib_clustering_doc, higher_supports_doc=False),
    Claim("C7a_correction_c_target", "doc1 'les objectifs'",
          "Wave C reaches 0.7 (zigzag) to 1.6 (flat) extension",
          float("nan"), s_c_ext_median),
    Claim("C7b_doc_scheme_gaps", "doc1 'les corrections'",
          "Every correction is either a zigzag or a flat",
          0.0, s_doc_unclassified_rate, needs_null=False),
    Claim("C7c_scheme_agreement", "doc1 vs Frost & Prechter",
          "Doc 1's B-depth classification agrees with the structural rule",
          1.0, s_classification_agreement, needs_null=False),
)


def evaluate(
    claim: Claim,
    frame: pd.DataFrame,
    asset: str,
    timeframe: str,
    pct: float,
    variant: str,
    n_surrogates: int = 400,
    kind: str = "bootstrap",
    seed: int = 0,
) -> Result:
    """Run one claim in one configuration, against its surrogate null."""
    observed = claim.statistic(frame, pct, variant)
    piv = pivots.zigzag(frame["high"].to_numpy(), frame["low"].to_numpy(), pct)
    n = len(waves.find_impulses(piv, variant))

    r = Result(claim=claim.key, asset=asset, timeframe=timeframe, threshold=pct,
               variant=variant, n=n, observed=observed, doc_value=claim.doc_value)

    if not claim.needs_null or not np.isfinite(observed):
        return r

    null = sg.surrogate_distribution(
        frame, lambda f: claim.statistic(f, pct, variant),
        n=n_surrogates, kind=kind, seed=seed,
    )
    if null.size:
        r.null_mean = float(np.mean(null))
        r.null_sd = float(np.std(null))
        r.z = z_against_null(observed, null)
        r.p = sg.two_sided_p(observed, null)
    return r
