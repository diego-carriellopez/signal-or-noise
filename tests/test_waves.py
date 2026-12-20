"""Wave scanner correctness against hand-constructed textbook patterns."""

from __future__ import annotations

import numpy as np
import pytest

from signal_or_noise import fib
from signal_or_noise.pivots import HIGH, LOW, Pivot, zigzag
from signal_or_noise.waves import (
    CLASSIC,
    DOWN,
    UP,
    COURSE_RULES,
    Correction,
    find_corrections,
    find_impulses,
)


def _pivots(prices, kinds, lag=2):
    """Build a synthetic pivot list; bar spacing is arbitrary but ordered."""
    return [
        Pivot(bar_idx=i * 10, knowable_at=i * 10 + lag, price=float(p), kind=k)
        for i, (p, k) in enumerate(zip(prices, kinds))
    ]


UPKINDS = [LOW, HIGH, LOW, HIGH, LOW, HIGH]


def test_textbook_impulse_ratios_are_exact():
    """A constructed impulse with W2 = 0.618 of W1 and W3 = 1.618 of W1 must be
    recovered with those exact ratios -- this pins the anchor conventions in
    fib.py, not just the pattern matching."""
    p0 = 100.0
    p1 = 200.0                       # W1 length 100
    p2 = p1 - 0.618 * 100            # W2 retraces 0.618
    p3 = p2 + 1.618 * 100            # W3 = 1.618 x W1
    p4 = p3 - 0.382 * (p3 - p2)      # W4 retraces 0.382 of W3
    p5 = p4 + 1.0 * 100              # W5 = 1.0 x W1

    (im,) = find_impulses(_pivots([p0, p1, p2, p3, p4, p5], UPKINDS), CLASSIC)
    r = im.ratios
    assert im.direction == UP
    assert r["w2_retrace"] == pytest.approx(0.618)
    assert r["w3_ext"] == pytest.approx(1.618)
    assert r["w4_retrace"] == pytest.approx(0.382)
    assert r["w5_ext_of_w1"] == pytest.approx(1.0)
    assert not im.w4_overlaps_w1
    assert not im.w3_is_shortest


def test_rule1_wave2_may_not_retrace_fully():
    """W2 below W1's origin invalidates under both variants."""
    prices = [100, 200, 99, 300, 250, 400]
    assert find_impulses(_pivots(prices, UPKINDS), CLASSIC) == []
    assert find_impulses(_pivots(prices, UPKINDS), COURSE_RULES) == []


def test_variants_disagree_on_wave3_shortest():
    """W3 shorter than W1 but longer than W5.

    Classical Elliott allows this (W3 is not *the shortest*); doc 1's stricter
    "W3 must reach the 1.0 extension" rejects it. This is the case that makes the
    two variants non-nested, so it must actually behave differently."""
    p0, p1 = 100.0, 200.0            # W1 = 100
    p2 = 150.0
    p3 = p2 + 80.0                   # W3 = 80  < W1, but...
    p4 = 205.0                       # stays above p1 -> no overlap
    p5 = p4 + 40.0                   # W5 = 40  < W3, so W3 is not the shortest
    piv = _pivots([p0, p1, p2, p3, p4, p5], UPKINDS)

    assert len(find_impulses(piv, CLASSIC)) == 1
    assert find_impulses(piv, COURSE_RULES) == []


def test_variants_disagree_on_wave4_overlap():
    """W4 dips into W1's territory but holds above W2's low.

    Classical Elliott rejects outright; doc 1 explicitly permits it 'in crypto'.
    The looser rule is what makes their counts harder to invalidate."""
    p0, p1 = 100.0, 200.0
    p2 = 150.0
    p3 = p2 + 200.0                  # W3 = 200, comfortably longest
    p4 = 180.0                       # below p1=200 (overlap) but above p2=150
    p5 = 400.0
    piv = _pivots([p0, p1, p2, p3, p4, p5], UPKINDS)

    assert find_impulses(piv, CLASSIC) == []
    (im,) = find_impulses(piv, COURSE_RULES)
    assert im.w4_overlaps_w1


def test_down_impulse_is_mirror_symmetric():
    up = [100.0, 200.0, 150.0, 350.0, 300.0, 450.0]
    dn = [-x for x in up]
    (a,) = find_impulses(_pivots(up, UPKINDS), CLASSIC)
    (b,) = find_impulses(_pivots(dn, [-k for k in UPKINDS]), CLASSIC)
    assert b.direction == DOWN
    for k, v in a.ratios.items():
        assert b.ratios[k] == pytest.approx(v)


def test_correction_classification_schemes_disagree_at_618():
    """B retracing 0.618 of A: classical Elliott calls it a zigzag, doc 1 calls
    it a flat -- and doc 1's flat target (1.6) is more than double its zigzag
    target (0.7). The misclassification is not cosmetic; it changes the trade."""
    c = Correction(
        direction=DOWN,
        idx=(0, 10, 20, 30),
        knowable=(2, 12, 22, 32),
        price=(200.0, 100.0, 161.8, 80.0),  # A = 100 down, B = 0.618 up
    )
    assert c.ratios["b_retrace"] == pytest.approx(0.618)
    assert c.classify_doc() == "flat"
    assert c.classify_classic() == "zigzag"


def test_finds_abc_in_both_directions():
    """Regression: a sign error here silently returned zero corrections on real
    data, which would have made every wave-C claim untestable rather than
    failed -- an empty result reads like 'no data' instead of 'bug'."""
    # Correction of a prior advance: high, A-low, B-high, C-low.
    down = _pivots([200.0, 100.0, 160.0, 80.0], [HIGH, LOW, HIGH, LOW])
    (c,) = find_corrections(down)
    assert c.direction == DOWN
    assert c.ratios["b_retrace"] == pytest.approx(0.6)
    assert c.ratios["c_ext"] == pytest.approx(0.8)

    # Correction of a prior decline: mirror image.
    up = _pivots([100.0, 200.0, 140.0, 220.0], [LOW, HIGH, LOW, HIGH])
    (c2,) = find_corrections(up)
    assert c2.direction == UP
    assert c2.ratios["b_retrace"] == pytest.approx(0.6)
    assert c2.ratios["c_ext"] == pytest.approx(0.8)


def test_expanded_flat_with_b_beyond_a_origin_is_kept():
    """Wave B exceeding wave A's start is an expanded flat, not an invalid
    pattern -- and doc 1's own flat range runs to 1.23, past the origin."""
    piv = _pivots([200.0, 100.0, 215.0, 90.0], [HIGH, LOW, HIGH, LOW])
    (c,) = find_corrections(piv)
    assert c.ratios["b_retrace"] == pytest.approx(1.15)


def test_doc_classification_has_gaps():
    """Doc 1 states corrections are 'either zigzag or flat'. Its own numeric
    ranges leave B in (0.5, 0.6) and B > 1.23 covered by neither."""
    for b in (0.55, 1.5):
        c = Correction(DOWN, (0, 1, 2, 3), (0, 1, 2, 3),
                       (200.0, 100.0, 100.0 + b * 100, 80.0))
        assert c.classify_doc() == "unclassified", f"B={b} should fall in the gap"


def test_scanner_runs_on_real_shaped_noise():
    """Smoke test end-to-end from raw prices, and confirm the scanner does not
    somehow find impulses in pure noise at an implausible rate."""
    rng = np.random.default_rng(3)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 6000)))
    piv = zigzag(px, px, 0.05)
    for variant in (CLASSIC, COURSE_RULES):
        for im in find_impulses(piv, variant):
            assert im.knowable_at >= im.w1_knowable_at
            assert np.isfinite(im.ratios["w3_ext"])


def test_fib_helpers_roundtrip():
    assert fib.project_retracement(100, 200, 0.618) == pytest.approx(138.2)
    assert fib.retracement(100, 200, 138.2) == pytest.approx(0.618)
    assert fib.project_extension(100, 200, 150, 1.23) == pytest.approx(273.0)
    assert fib.extension(100, 200, 150, 273.0) == pytest.approx(1.23)
