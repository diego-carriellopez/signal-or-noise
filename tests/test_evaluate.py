"""Validation of the inference stack.

`test_noise_is_not_anointed` is to this phase what the driftless-GBM test was to
the grid simulator: feed the whole evaluation machinery pure noise and require it
to say no. If a harness cannot reject randomness it cannot endorse anything, and
every positive result it produces afterwards is uninterpretable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from signal_or_noise.evaluate import (
    deflated_sharpe,
    expected_max_sharpe,
    hansen_spa,
    pbo_cscv,
    sharpe,
    t_stat,
    walk_forward_splits,
)


def _noise_panel(n_obs=1500, n_strat=20, seed=0, mu=0.0, sd=0.01):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.normal(mu, sd, (n_obs, n_strat)),
        index=pd.date_range("2020-01-01", periods=n_obs, freq="1D", tz="UTC"),
        columns=[f"s{i}" for i in range(n_strat)],
    )


# --- the calibration test ----------------------------------------------------

def test_noise_is_not_anointed():
    """20 zero-edge strategies. The best shows a flattering raw Sharpe purely by
    selection, and DSR must decline to endorse it."""
    df = _noise_panel(seed=1)
    raw = df.apply(lambda c: sharpe(c))
    best = raw.idxmax()

    assert raw[best] > 0.3, "fixture too tame to exercise the selection problem"

    d = deflated_sharpe(df[best], n_trials=df.shape[1], sr_variance=float(np.var(raw / np.sqrt(365))))
    assert d["dsr"] < 0.95, f"DSR {d['dsr']:.3f} endorsed a noise strategy"


def test_pbo_is_calibrated_across_realisations():
    """PBO averages ~0.5 on zero-edge strategies -- but only in expectation.

    On any single realisation it ranges from ~0.07 to ~0.96 (sd ~0.25), because
    within one finite sample some columns genuinely do hold a higher mean
    throughout, and CSCV correctly detects that persistence. Asserting the noise
    level on one draw would be testing the seed, not the estimator.

    The practical consequence carries into reporting: a single PBO number for a
    real strategy is noisy and must not be read as a precise probability.
    """
    vals = []
    for s in range(30):
        rng = np.random.default_rng(100 + s)
        vals.append(pbo_cscv(pd.DataFrame(rng.normal(0, 0.01, (800, 20))), 8)["pbo"])
    assert 0.4 < float(np.mean(vals)) < 0.6, f"mean PBO {np.mean(vals):.3f} miscalibrated"


def test_pbo_detects_constructed_overfitting():
    """Strategies identical but for noise, with any persistent edge removed, so
    in-sample ranking cannot generalise. PBO must approach 1."""
    rng = np.random.default_rng(200)
    base = rng.normal(0, 0.01, 800)
    cols = {}
    for i in range(20):
        e = rng.normal(0, 0.01, 800)
        cols[i] = base + e - e.mean()
    assert pbo_cscv(pd.DataFrame(cols), 8)["pbo"] > 0.8


def test_spa_does_not_reject_on_noise():
    df = _noise_panel(seed=2)
    bench = pd.Series(0.0, index=df.index)
    r = hansen_spa(df, bench, n_boot=400)
    assert r["spa_p"] > 0.05, f"SPA rejected the null on pure noise (p={r['spa_p']:.3f})"


def test_spa_rejects_a_genuine_edge():
    """Power check: an implanted edge must be detected, or the test is vacuous."""
    df = _noise_panel(seed=3)
    df["winner"] = np.random.default_rng(9).normal(0.004, 0.01, len(df))
    bench = pd.Series(0.0, index=df.index)
    r = hansen_spa(df, bench, n_boot=400)
    assert r["spa_p"] < 0.05
    assert r["best"] == "winner"


# --- DSR mechanics -----------------------------------------------------------

def test_dsr_falls_as_trials_rise():
    """The core property: the same track record is worth less the harder you
    searched for it."""
    rng = np.random.default_rng(4)
    r = rng.normal(0.0012, 0.01, 1200)
    prev = 1.1
    for n in (1, 10, 100, 1000, 10_000):
        d = deflated_sharpe(r, n_trials=n, sr_variance=1.0 / len(r))
        assert d["dsr"] <= prev + 1e-9, f"DSR rose from {prev} at n_trials={n}"
        prev = d["dsr"]


def test_expected_max_sharpe_grows_with_trials():
    v = 1.0 / 1000
    vals = [expected_max_sharpe(n, v) for n in (2, 10, 100, 1000)]
    assert all(b > a for a, b in zip(vals, vals[1:]))


def test_dsr_rejects_a_strong_real_edge_less_than_a_weak_one():
    rng = np.random.default_rng(5)
    strong = deflated_sharpe(rng.normal(0.004, 0.01, 1200), 50, sr_variance=1 / 1200)
    weak = deflated_sharpe(rng.normal(0.0005, 0.01, 1200), 50, sr_variance=1 / 1200)
    assert strong["dsr"] > weak["dsr"]


def test_dsr_handles_degenerate_input():
    assert not np.isfinite(deflated_sharpe(np.zeros(50), 10)["dsr"])
    assert not np.isfinite(deflated_sharpe(np.array([0.01, 0.02]), 10)["dsr"])


# --- PBO mechanics -----------------------------------------------------------

def test_pbo_low_when_one_strategy_genuinely_dominates():
    """A persistently better strategy should keep winning out-of-sample, so PBO
    must drop well below the 0.5 noise level."""
    df = _noise_panel(seed=6, n_strat=10)
    df["real"] = np.random.default_rng(7).normal(0.003, 0.008, len(df))
    p = pbo_cscv(df, n_splits=10)
    assert p["pbo"] < 0.25, f"PBO {p['pbo']:.2f} too high for a dominant strategy"
    assert p["n_combos"] > 100


# --- walk-forward ------------------------------------------------------------

def test_walk_forward_splits_are_disjoint_and_purged():
    idx = pd.date_range("2020-01-01", periods=1000, freq="1D", tz="UTC")
    splits = walk_forward_splits(idx, n_splits=4, embargo=5, purge=20)
    assert splits
    for s in splits:
        assert s.train[-1] < s.test[0], "train must precede test"
        gap = (s.test[0] - s.train[-1]).days
        assert gap >= 20, f"purge gap only {gap} days; lookback overlap would leak"
        assert len(set(s.train) & set(s.test)) == 0


def test_sharpe_and_tstat_agree_in_sign():
    rng = np.random.default_rng(8)
    for mu in (-0.002, 0.0, 0.002):
        r = rng.normal(mu, 0.01, 800)
        s, t = sharpe(r), t_stat(r)
        assert np.sign(s) == np.sign(t)
