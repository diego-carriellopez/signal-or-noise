"""The sign convention and market-neutrality of the macro claim tests.

Both of these were wrong in the first version of scripts/macro_claims.py and
both failed silently, producing a confident PASS on a claim that does not hold:

  * `rank(pct=True) - 0.5` leaves a constant net long, because pandas' pct
    ranks average (n+1)/2n rather than 0.5. That manufactured roughly +2.6%/yr
    of spurious return from plain equity beta.
  * the weights were built as -direction * rank, which is long the losing side
    of a negative claim, inverting every verdict.

Neither is visible by reading the output: the magnitudes look reasonable either
way. They are only caught by data with a known answer.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("macro_claims", ROOT / "scripts" / "macro_claims.py")
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)


def _panel(n_q=200, n_c=8, beta=0.0, seed=0, market_mean=0.02, market_sd=0.08):
    """Signal and forward return with a known relation.

    `beta` is the true signal-return slope: negative means a high signal
    predicts a low return, which is Baron & Xiong's claim.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1980-03-31", periods=n_q, freq="QE")
    cols = [f"C{i}" for i in range(n_c)]
    sig = pd.DataFrame(rng.normal(size=(n_q, n_c)), index=idx, columns=cols)
    mkt = rng.normal(market_mean, market_sd, size=(n_q, 1))   # common equity factor
    fwd = pd.DataFrame(beta * sig.values + rng.normal(0, 0.05, (n_q, n_c)) + mkt,
                       index=idx, columns=cols)
    return sig, fwd


def test_weights_sum_to_zero_every_quarter():
    """Assert on the book itself.

    Checking the *return* instead is too weak: with the original net-long bug
    the no-signal book earned only +0.3% on synthetic data, inside any
    tolerance loose enough not to be flaky, while on real data the same bug was
    worth +2.6%/yr. The weights are unambiguous where the mean is not.
    """
    sig, fwd = _panel(beta=0.0)
    w = mc.cross_sectional_weights(sig, fwd, direction=-1)
    net = w.sum(axis=1)
    assert net.abs().max() < 1e-9, f"net exposure {net.abs().max():.2e}, book not neutral"
    gross = w.abs().sum(axis=1).dropna()
    assert np.allclose(gross, 1.0), "gross exposure should be 1.0 each quarter"


def test_pct_rank_minus_half_is_not_neutral():
    """Pin the specific mistake, so it cannot come back by a different route."""
    sig, _ = _panel(beta=0.0, n_c=8)
    naive = sig.rank(axis=1, pct=True) - 0.5
    assert naive.sum(axis=1).abs().min() > 0.4, (
        "pct ranks average (n+1)/2n; subtracting 0.5 leaves a net long. If this "
        "ever passes, pandas changed and cross_sectional_weights needs rechecking."
    )
    demeaned = sig.rank(axis=1, pct=True)
    demeaned = demeaned.sub(demeaned.mean(axis=1), axis=0)
    assert demeaned.sum(axis=1).abs().max() < 1e-12


def test_no_signal_book_earns_nothing_under_a_strong_market():
    """With a large common factor, any leaked net exposure is obvious."""
    sig, fwd = _panel(beta=0.0, market_mean=0.10, market_sd=0.02)
    r = mc.cross_sectional(sig, fwd, direction=-1).dropna()
    assert abs(r.mean()) < 0.004, f"no-signal book earned {r.mean():.4f}; exposure leaking"


def test_negative_claim_pays_when_the_claim_is_true():
    sig, fwd = _panel(beta=-0.04)
    r = mc.cross_sectional(sig, fwd, direction=-1).dropna()
    assert r.mean() > 0.005, f"true negative claim should pay, got {r.mean():.4f}"


def test_negative_claim_loses_when_the_relation_is_reversed():
    sig, fwd = _panel(beta=+0.04)
    r = mc.cross_sectional(sig, fwd, direction=-1).dropna()
    assert r.mean() < -0.005, f"false negative claim should lose, got {r.mean():.4f}"


def test_positive_claim_pays_when_the_claim_is_true():
    sig, fwd = _panel(beta=+0.04)
    r = mc.cross_sectional(sig, fwd, direction=+1).dropna()
    assert r.mean() > 0.005, f"true positive claim should pay, got {r.mean():.4f}"


def test_publication_lag_is_measured_not_assumed():
    """The BIS credit lag must stay longer than GDP's; they are both quarterly
    and assuming one lag for both hands the credit signal free lookahead."""
    from signal_or_noise import macro
    assert macro.lag_for("QUSPAM770A")[1] > macro.lag_for("GDP")[1]
    assert macro.lag_for("QGBPAM770A") == macro.lag_for("QUSPAM770A")


def test_as_known_moves_observations_forward_only():
    from signal_or_noise import macro
    s = pd.Series([1.0, 2.0, 3.0],
                  index=pd.to_datetime(["2000-01-01", "2000-04-01", "2000-07-01"]),
                  name="QUSPAM770A")
    k = macro.as_known(s)
    assert (k.index > s.index).all(), "publication lag must never move data earlier"
    assert (k.index[0] - s.index[0]).days > 250, "BIS lag should be about 3 quarters"
