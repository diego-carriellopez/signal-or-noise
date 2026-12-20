"""The century-scale check on this project's own negative results.

FINDINGS 16-20 could not distinguish momentum from luck on 2,178 days of one
market. The obvious objection is that the window is short and the market
strange. These tests guard the data path that answers it -- the published
factor returns of the researchers who discovered both momentum families, over
99.8 and 41.4 years -- and the two parsing details that would silently corrupt
the answer rather than raise.
"""
import sys
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from signal_or_noise import aqr, french, verify

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def umd():
    if not (ROOT / "data" / "french" / "umd_monthly.parquet").exists():
        pytest.skip("UMD not cached")
    return french.momentum()


@pytest.fixture(scope="module")
def tsmom():
    if not (ROOT / "data" / "aqr" / "tsmom_monthly.parquet").exists():
        pytest.skip("AQR TSMOM not cached")
    return aqr.tsmom()


def test_the_annual_block_never_leaks_into_the_monthly_one(umd):
    """The `len(key) != 6` check in `_monthly_block` is load-bearing.

    Fama-French factor files put a monthly table first and an annual one
    after it, both keyed by an integer. The only thing separating them is
    YYYYMM against YYYY. If annual rows are appended as months, nothing
    raises: the series just gets longer, the extra rows have ~10x the
    volatility of a month, and every statistic annualised by sqrt(12) is
    wrong in a way no exception reports.
    """
    idx = pd.DatetimeIndex(umd.index)
    assert idx.is_monotonic_increasing and idx.is_unique
    # every observation sits on a month end...
    assert (idx == idx + pd.offsets.MonthEnd(0)).all()
    # ...and there is exactly one per month, with no gaps
    months = (idx.year * 12 + idx.month)
    assert np.array_equal(np.diff(months), np.ones(len(idx) - 1))


def test_a_monthly_block_parser_stops_at_the_annual_table():
    """Same check, driven by a file rather than inferred from a good one."""
    text = "\n".join([
        "Some prose header",
        ",Mom",
        "192701,  0.50",
        "192702, -1.25",
        "",
        "  Annual Factors: January-December",
        ",Mom",
        "1927,  6.00",
        "1928, -3.00",
    ])
    df = french._monthly_block(text, "Mom", ["Mom"])
    assert len(df) == 2
    assert list(df.index.year) == [1927, 1927]
    assert df["Mom"].iloc[0] == pytest.approx(0.005)


def test_the_aqr_header_is_found_by_content_not_by_row_number():
    """`header=17` would break silently the next time AQR adds a line of prose.

    Silently, because the first data row would become the column names: the
    frame still parses, one month vanishes, and the index shifts.
    """
    raw = pd.DataFrame([
        ["AQR Capital Management, LLC", None, None],
        [None, None, None],
        ["This file contains...", None, None],
        [None, "TSMOM", "TSMOM^CM"],
        ["1985-01-31", 0.04, -0.01],
    ])
    assert aqr._find_header(raw) == 3

    with pytest.raises(ValueError, match="layout changed"):
        aqr._find_header(pd.DataFrame([["prose"], ["more prose"]]))


def test_both_momentum_families_cover_the_eras_they_claim_to(umd, tsmom):
    assert len(umd) > 1_150                      # ~99.8 years of months
    assert umd.index[0].year <= 1927
    assert len(tsmom) > 480                      # ~41.4 years
    assert tsmom.index[0].year <= 1985
    assert "TSMOM" in tsmom.columns
    # excess returns as decimals, not percent: a monthly factor return of 40%
    # would be extraordinary, 40.0 would mean the /100 was forgotten
    assert umd.abs().max() < 1.0
    assert tsmom["TSMOM"].abs().max() < 1.0


def _sr(x, ppy=12.0):
    x = x.dropna()
    return float(x.mean() / x.std() * np.sqrt(ppy))


def test_neither_post_publication_sample_clears_its_detection_floor(umd, tsmom):
    """The finding, stated as a test rather than a paragraph.

    Both factors clear the bar comfortably over their full history: momentum
    was real, and this is not an argument that it was not. Split at the
    PUBLICATION DATE of the paper that described each -- a date fixed before
    anyone looked at the series -- neither post-publication sample clears the
    Sharpe that this project's own `minimum_detectable_sharpe` says a sample
    that length can distinguish from zero at 80% power.

    The split has to be the publication date and not a date picked from the
    data. Checked against "since 2000" this test FAILED on TSMOM, which scores
    0.674 against a floor of 0.546 over that window -- the 2000s were still a
    good decade for it and the weakness is confined to the 2010s. Moving the
    cut to 2010 to make the claim work would have been fitting the break point
    to the answer.
    """
    for name, s, published in (("UMD", umd, "1993-01-01"),
                               ("TSMOM", tsmom["TSMOM"], aqr.PUBLISHED)):
        full = s.dropna()
        assert _sr(full) > verify.minimum_detectable_sharpe(
            len(full) / 12.0, 1, 12.0), f"{name} full sample should clear"

        post = s.loc[published:].dropna()
        floor = verify.minimum_detectable_sharpe(len(post) / 12.0, 1, 12.0)
        assert 0 < _sr(post) < floor, (
            f"{name} after publication scores {_sr(post):.3f} against a floor "
            f"of {floor:.3f} -- if this now passes, the finding has changed")


def test_momentum_has_had_a_bad_stretch_before(umd):
    """The counterweight, pinned so the file cannot be read as an obituary.

    UMD scored -0.01 over the whole of the 1930s and +1.36 over the 1950s. A
    weak decade is not new and is not evidence the effect has gone; it is
    evidence that decades are short. Any reading of FINDINGS 21 as "momentum
    is dead" is contradicted by this test, which is why it exists.
    """
    x = umd.dropna()
    g = {k: _sr(v) for k, v in x.groupby((x.index.year // 10) * 10)
         if len(v) >= 120}
    assert g[1930] < 0.05, g[1930]
    assert g[1950] > 1.0, g[1950]
    # and the worst 12 months on record predate the publication by 60 years
    worst = x.rolling(12).sum().idxmin()
    assert worst.year < 1940, worst


def test_the_weak_stretch_is_recent_in_both_families(umd, tsmom):
    """A shape claim that uses no publication date at all.

    For each factor, every one of its post-2000 full decades scores below the
    MEDIAN of its pre-2000 full decades. Deliberately not "below the minimum":
    that is false for UMD, whose 1930s were worse than its 2010s, and the first
    version of this test asserted it and failed.

    The two factors carry very different weight here. UMD has seven full
    pre-2000 decades, so its median is a median. TSMOM starts in 1985, so it
    has exactly one -- the 1990s -- and for it this is a comparison against a
    single decade, which is thin. Said plainly rather than hidden behind the
    word "median".
    """
    for name, s in (("UMD", umd), ("TSMOM", tsmom["TSMOM"])):
        x = s.dropna()
        full = {k: _sr(v) for k, v in x.groupby((x.index.year // 10) * 10)
                if len(v) >= 120}
        old = [v for k, v in full.items() if k < 2000]
        new = [v for k, v in full.items() if k >= 2000]
        assert len(old) >= 1 and len(new) >= 1, name
        assert max(new) < float(np.median(old)), (
            f"{name}: best post-2000 decade {max(new):.2f} is not below the "
            f"pre-2000 median {np.median(old):.2f}")


def test_this_projects_own_signals_measure_momentum_but_do_not_clear_the_bar():
    """Separates 'the effect is gone' from 'my code is wrong', and pins both halves.

    Every null result in FINDINGS 16-21 is consistent with both, and section 21
    on its own cannot tell them apart: it tests the PUBLISHED factor returns,
    not this project's implementation of them. So `signals.xsmom` -- the exact
    function BREAKOUT and REVERSAL are built from, unmodified -- is run on Ken
    French's 48 industry portfolios over 1926-1992, the era UMD scored t = +4.3
    in.

    Two things are asserted, because the answer has two halves and the first
    version of this test only checked the flattering one. It compared the RAW
    Sharpe to the floor and passed. That is a weaker test than the product this
    repository sells: the series carries a lag-1 autocorrelation of +0.143,
    which inflates a naively annualised Sharpe by 14%.

      1. The signals DO measure momentum: raw +0.494 against UMD's own +0.533
         over the same era, two implementations 0.04 of Sharpe apart.
      2. They do NOT clear the bar at the honest trial count. De-smoothed,
         charged for the three specs that were run, +0.433 falls 0.015 short of
         a 0.448 floor. Charged for one it clears. Three is what was run.
    """
    cache = ROOT / 'data' / 'french' / 'industries_vw_monthly.parquet'
    if not cache.exists():
        pytest.skip('French industry portfolios not cached')

    from signal_or_noise import signals
    rets = french.industries()
    px = (1.0 + rets).cumprod()

    sig = signals.xsmom(px, lookback=12, quantile=0.3, skip=1)
    s = sig.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    gross = s.abs().sum(axis=1)
    scale = (1.0 / gross).clip(upper=1.0).replace([np.inf, -np.inf], 1.0).fillna(1.0)
    held = s.mul(scale, axis=0).shift(1)
    r = (held * rets).sum(axis=1).dropna().loc[:'1992-12-31']

    raw = float(r.mean() / r.std() * np.sqrt(12))
    assert raw == pytest.approx(0.494, abs=0.02), (
        f'raw Sharpe {raw:.3f} is no longer within 0.04 of UMD +0.533 over the '
        f'same era -- the signals have stopped measuring momentum')

    ac = float(r.autocorr(1))
    assert ac > 0.10, f'lag-1 autocorrelation {ac:.3f}: the de-smoothing below '\
                      f'is only meaningful because industry baskets persist'

    def verdict(n_trials):
        rec = verify.TrackRecord(name='x', years=len(r) / 12.0, sharpe=raw,
                                 n_trials=n_trials, periods_per_year=12.0,
                                 autocorr=ac)
        return verify.assess(rec)

    one, three = verdict(1), verdict(3)
    assert one.sharpe_corrected == pytest.approx(0.433, abs=0.02)
    assert one.sharpe_corrected < raw, 'de-smoothing must reduce, not inflate'
    assert one.verdict == 'ESTABLISHED', one.reasons
    # ...and the honest count of three, which is what the script runs.
    assert three.verdict == 'NOT ESTABLISHED', three.reasons
    assert three.sharpe_corrected < three.mde
    assert three.mde - three.sharpe_corrected < 0.05, (
        'it misses by a hair, and the write-up says so; if the gap has grown, '
        'the claim that this is marginal is no longer accurate')


def test_the_poc_calibration_numbers_are_the_measured_ones(umd, tsmom):
    """The calibration card on docs/poc.html must not drift from the data.

    Those five rows are literals in `scripts/build_poc.py`, because the page
    build has to work without the French and AQR caches present. Literals rot.
    This re-derives each one from the cached series and fails if the page is
    quoting a number the data no longer supports -- which matters more here
    than anywhere else in the repo, since the card's whole claim is that these
    are measured rather than chosen.

    AQR reconstructs its full history on every update, so the AQR rows are
    allowed a wider tolerance than the French ones: a refresh legitimately
    moves them a little, and that is a property of the source, not drift.
    """
    import sys
    sys.path.insert(0, str(ROOT / 'scripts'))
    from build_poc import DEMO

    rows = {d[0]: d for d in DEMO if d[8] == 'known answer'}
    assert len(rows) == 5, sorted(rows)

    ts = tsmom['TSMOM']
    expected = {
        'UMD, 1927-1992': (umd.loc[:'1992-12-31'], 0.01),
        'UMD, 1993-2026': (umd.loc['1993-01-01':], 0.01),
        'AQR TSMOM, 1985-2011': (ts.loc[:'2011-12-31'], 0.05),
        'AQR TSMOM, 2012-2026': (ts.loc['2012-01-01':], 0.05),
    }
    for name, (series, tol) in expected.items():
        x = series.dropna()
        _, years, sharpe, trials, ppy, ac, _, _, _ = rows[name]
        assert ppy == 12.0 and trials == 1
        assert years == pytest.approx(len(x) / 12.0, abs=0.1), name
        assert sharpe == pytest.approx(_sr(x), abs=tol), name
        assert ac == pytest.approx(float(x.autocorr(1)), abs=0.02), name

    # ...and our own re-implementation, which is the row that fails the bar.
    from signal_or_noise import signals
    rets = french.industries()
    s = signals.xsmom((1.0 + rets).cumprod(), lookback=12, quantile=0.3, skip=1)
    s = s.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    g = s.abs().sum(axis=1)
    sc = (1.0 / g).clip(upper=1.0).replace([np.inf, -np.inf], 1.0).fillna(1.0)
    own = (s.mul(sc, axis=0).shift(1) * rets).sum(axis=1).dropna().loc[:'1992-12-31']
    _, years, sharpe, trials, ppy, ac, _, _, _ = rows['our own xsmom, 1926-1992']
    assert trials == 3, 'the page must charge for all three specs that were run'
    assert years == pytest.approx(len(own) / 12.0, abs=0.1)
    assert sharpe == pytest.approx(_sr(own), abs=0.01)
    assert ac == pytest.approx(float(own.autocorr(1)), abs=0.02)


# --- section 23: was it arbitraged away? ------------------------------------

def test_the_two_size_legs_are_not_the_same_series():
    """The whole test collapses if `small` and `big` are accidentally equal.

    A difference-in-differences of +0.012 is indistinguishable from the result
    you would get by subtracting a series from itself, so the legs have to be
    shown to be genuinely different portfolios before the null means anything.
    """
    try:
        legs = french.size_momentum_legs()
    except Exception:
        pytest.skip("size/momentum portfolios not cached")

    assert list(legs.columns) == ["small", "big"]
    assert len(legs) > 1000
    rho = float(legs["small"].corr(legs["big"]))
    assert 0.5 < rho < 0.95, (
        f"legs correlate {rho:.3f}: too low and they are not both momentum, "
        f"too high and the comparison has no power")
    # Different enough to carry different answers, over the full sample.
    import numpy as np
    s = lambda x: float(x.mean() / x.std() * np.sqrt(12.0))
    assert abs(s(legs["small"]) - s(legs["big"])) > 0.1


def test_capacity_does_not_explain_the_decay():
    """Section 23's claim, which is a NULL -- so it needs its power stated.

    The capacity argument predicts the big-cap leg decays more than the small
    one. It does not: the difference is +0.012 against a standard error of
    0.300. This test pins both the point estimate and the fact that the test
    could have detected a real effect of the size the argument implies.
    """
    import numpy as np
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import decay_cause as C
        legs = french.size_momentum_legs()
    except Exception:
        pytest.skip("size/momentum portfolios not cached")

    small, big = C.decay(legs["small"]), C.decay(legs["big"])
    # Both legs decayed, and by amounts that are not individually significant.
    assert small["decay"] > 0 and big["decay"] > 0
    assert small["p"] > 0.05 and big["p"] > 0.05

    did = big["decay"] - small["decay"]
    sed = float(np.sqrt(big["se"] ** 2 + small["se"] ** 2))
    assert abs(did) < 0.05, f"difference-in-differences moved to {did:+.3f}"
    assert sed < 0.4, sed

    # Stating the power rather than claiming the null proves equality: this
    # design would detect a differential of about 0.6 of Sharpe at 80% power,
    # and the capacity argument implies one at least that large if big-cap
    # momentum were competed away while small-cap momentum was not.
    detectable = 2.8 * sed
    assert detectable < 1.2, detectable
    assert abs(did) < detectable / 4

    # And the pre-publication ordering, which needs no statistics: the
    # arbitrageable leg was already the weaker one before the paper.
    assert big["pre"] < small["pre"], (big["pre"], small["pre"])
