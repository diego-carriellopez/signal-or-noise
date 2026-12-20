"""Layer 4: covariance shrinkage, sizing methods, and the diversification metric.

The metric is the dangerous part. The first version measured weight
concentration and called it diversification: it returned n whenever risk
contributions were equal, regardless of correlation, which scored a 25-name
crypto book at 16 "bets" against a true figure near 1.8 -- and flattered risk
parity by construction, since equalising contributions is what risk parity
does. These tests pin the difference.
"""

import numpy as np
import pandas as pd
import pytest

from signal_or_noise import construct


def _returns(spec, n=800, seed=0):
    """spec: dict name -> (factor_loading, idio_vol). One shared factor."""
    rng = np.random.default_rng(seed)
    f = rng.normal(0, 0.02, n)
    return pd.DataFrame({k: load * f + rng.normal(0, idio, n)
                         for k, (load, idio) in spec.items()})


def test_effective_bets_responds_to_correlation_not_weight_equality():
    """The bug: equal risk contributions returned n however correlated."""
    ind = _returns({f"a{i}": (0.0, 0.02) for i in range(4)})
    dup = _returns({f"b{i}": (1.0, 0.0005) for i in range(4)})
    w = pd.Series(0.25, index=ind.columns)
    c_ind = construct.shrunk_covariance(ind)
    c_dup = construct.shrunk_covariance(dup)
    eb_ind = construct.effective_bets(w, c_ind)
    eb_dup = construct.effective_bets(pd.Series(0.25, index=dup.columns), c_dup)
    assert eb_ind > 3.0, f"4 independent assets should be ~4 bets, got {eb_ind:.2f}"
    assert eb_dup < 1.2, f"4 near-identical assets should be ~1 bet, got {eb_dup:.2f}"
    assert eb_ind > 2.5 * eb_dup, "the metric must separate these two cases"


def test_effective_bets_is_zero_for_an_empty_book():
    ind = _returns({f"a{i}": (0.0, 0.02) for i in range(3)})
    cov = construct.shrunk_covariance(ind)
    assert construct.effective_bets(pd.Series(0.0, index=ind.columns), cov) == 0.0


def test_both_breadth_measures_agree_on_the_extremes():
    ind = _returns({f"a{i}": (0.0, 0.02) for i in range(5)})
    cov = construct.shrunk_covariance(ind)
    w = pd.Series(0.2, index=ind.columns)
    assert construct.effective_bets(w, cov) > 3.5
    assert construct.avg_correlation_bets(cov) > 3.5


# --- shrinkage ---------------------------------------------------------------

def test_shrinkage_intensity_is_a_valid_fraction():
    r = _returns({f"a{i}": (1.0, 0.01) for i in range(12)})
    cov = construct.shrunk_covariance(r)
    k = cov.attrs["shrinkage"]
    assert 0.0 <= k <= 1.0, f"intensity {k} outside [0,1]"


def test_shrunk_covariance_stays_positive_definite():
    """Inverting a near-singular matrix is what makes optimisers blow up. With
    more assets than observations the sample matrix is singular; the shrunk one
    must not be."""
    r = _returns({f"a{i}": (1.0, 0.01) for i in range(40)}, n=70)
    cov = construct.shrunk_covariance(r, min_periods=60)
    vals = np.linalg.eigvalsh(cov.to_numpy())
    assert vals.min() > 0, f"smallest eigenvalue {vals.min():.2e}"


def test_shrunk_covariance_refuses_too_short_a_window():
    r = _returns({f"a{i}": (1.0, 0.01) for i in range(5)}, n=20)
    with pytest.raises(ValueError):
        construct.shrunk_covariance(r, min_periods=60)


def test_diagonal_variances_are_preserved_by_the_target():
    """The constant-correlation target keeps each asset's own variance, so
    shrinkage must not distort the diagonal."""
    r = _returns({"a": (1.0, 0.01), "b": (1.0, 0.05), "c": (0.0, 0.03)})
    cov = construct.shrunk_covariance(r)
    sample_var = r.var(ddof=0)
    for c in r.columns:
        assert cov.loc[c, c] == pytest.approx(sample_var[c], rel=0.02)


# --- sizing methods -----------------------------------------------------------

def test_every_method_normalises_gross_to_one():
    r = _returns({f"a{i}": (1.0, 0.02) for i in range(8)})
    cov = construct.shrunk_covariance(r)
    signs = pd.Series([1.0, -1.0] * 4, index=r.columns)
    for name, fn in construct.METHODS.items():
        w = fn(signs, cov)
        assert w.abs().sum() == pytest.approx(1.0, rel=1e-9), name


def test_methods_respect_the_signal_directions():
    """Sizing chooses magnitudes; it must never flip a signal's sign."""
    r = _returns({f"a{i}": (1.0, 0.02) for i in range(6)})
    cov = construct.shrunk_covariance(r)
    signs = pd.Series([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], index=r.columns)
    for name, fn in construct.METHODS.items():
        w = fn(signs, cov)
        held = w[w != 0]
        assert (np.sign(held) == np.sign(signs[held.index])).all(), name


def test_zero_signal_names_get_zero_weight():
    r = _returns({f"a{i}": (1.0, 0.02) for i in range(6)})
    cov = construct.shrunk_covariance(r)
    signs = pd.Series([1.0, 0.0, 1.0, 0.0, -1.0, 0.0], index=r.columns)
    for name, fn in construct.METHODS.items():
        w = fn(signs, cov)
        assert (w[signs == 0] == 0).all(), name


def test_risk_parity_equalises_risk_contributions():
    r = _returns({"hi": (1.0, 0.04), "lo": (1.0, 0.002), "ind": (0.0, 0.02)})
    cov = construct.shrunk_covariance(r)
    w = construct.equal_risk_contribution(pd.Series(1.0, index=r.columns), cov)
    c = cov.to_numpy()
    wv = w.to_numpy()
    rc = wv * (c @ wv)
    rc = rc / rc.sum()
    assert rc.max() - rc.min() < 0.12, f"contributions not equalised: {rc}"


def test_inverse_vol_gives_more_weight_to_the_quieter_asset():
    r = _returns({"loud": (0.0, 0.08), "quiet": (0.0, 0.01)})
    cov = construct.shrunk_covariance(r)
    w = construct.inverse_vol(pd.Series(1.0, index=r.columns), cov)
    assert w["quiet"] > w["loud"]


def test_min_variance_bound_caps_concentration():
    """Unbounded, inverting a covariance matrix concentrates; the bound is the
    honest admission that it needs a constraint to be usable."""
    r = _returns({f"a{i}": (1.0, 0.02) for i in range(10)})
    cov = construct.shrunk_covariance(r)
    signs = pd.Series(1.0, index=r.columns)
    w = construct.min_variance(signs, cov, bound=2.0)
    assert w.abs().max() <= 2.0 / len(r.columns) / w.abs().sum() + 1e-9 or \
           w.abs().max() <= 0.5, "bound should limit any single weight"


def test_single_name_book_does_not_crash():
    r = _returns({f"a{i}": (1.0, 0.02) for i in range(4)})
    cov = construct.shrunk_covariance(r)
    signs = pd.Series([1.0, 0.0, 0.0, 0.0], index=r.columns)
    for name, fn in construct.METHODS.items():
        w = fn(signs, cov)
        assert np.isfinite(w.to_numpy()).all(), name
