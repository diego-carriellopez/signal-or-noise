"""The product has to be right, so it is pinned harder than the research code.

The load-bearing test is `test_closed_form_matches_the_series_version`: the
whole premise is that we can answer from three numbers in an email, which is
only true if the summary-statistic path agrees with the path that reads the
actual returns.
"""
import numpy as np
import pytest

from signal_or_noise import verify
from signal_or_noise.evaluate import deflated_sharpe
from signal_or_noise.verify import (
    REFERENCE, TrackRecord, assess, autocorrelation_inflation,
    bonferroni_haircut, deflated_sharpe_from_moments,
    minimum_detectable_sharpe, selection_benchmark, years_to_confirm,
)


def test_closed_form_matches_the_series_version():
    """Summary-stat DSR must equal the one computed from the raw returns."""
    rng = np.random.default_rng(20261218)
    r = rng.normal(0.006, 0.030, size=240)          # 20 years monthly
    from scipy import stats as st
    sr_ann = r.mean() / r.std(ddof=1) * np.sqrt(12)
    series = deflated_sharpe(r, n_trials=25, periods=12.0)
    closed = deflated_sharpe_from_moments(
        sr_ann, years=20.0, n_trials=25, periods_per_year=12.0,
        skew=float(st.skew(r)), kurtosis=float(st.kurtosis(r, fisher=False)))
    assert closed["dsr"] == pytest.approx(series["dsr"], abs=1e-9)
    assert closed["sr0"] == pytest.approx(series["sr0"], abs=1e-9)


def test_more_history_lowers_the_detection_floor():
    floors = [minimum_detectable_sharpe(y, n_trials=1) for y in (1, 3, 10, 30)]
    assert floors == sorted(floors, reverse=True)
    assert all(np.isfinite(f) for f in floors)


def test_more_trials_raise_the_detection_floor():
    """Searching harder makes the evidence weaker, not stronger."""
    floors = [minimum_detectable_sharpe(10.0, n_trials=n)
              for n in (1, 10, 100, 1000)]
    assert floors == sorted(floors)


def test_selection_benchmark_is_zero_for_a_single_try():
    assert selection_benchmark(1, 240) == 0.0
    assert selection_benchmark(100, 240) > 0.5


def test_years_to_confirm_inverts_the_detection_floor():
    """Round trip: the floor at N years, fed back, must return N years."""
    for years, n in ((5.0, 1), (12.0, 20), (3.0, 200)):
        s = minimum_detectable_sharpe(years, n_trials=n, two_sided=True)
        back = years_to_confirm(s, n_trials=n, two_sided=True)
        assert back == pytest.approx(years, rel=2e-3)


def test_an_unreachable_claim_never_confirms():
    """With enough trials the bar can outrun the evidence permanently."""
    assert years_to_confirm(0.02, n_trials=10_000) == float("inf")
    assert years_to_confirm(-1.0) == float("inf")


def test_two_sided_is_stricter_than_one_sided():
    a = minimum_detectable_sharpe(10.0, two_sided=True)
    b = minimum_detectable_sharpe(10.0, two_sided=False)
    assert a > b
    assert (a - b) / b > 0.05        # the ~30% swing of FINDINGS 15, in kind


def test_haircut_is_negligible_for_one_trial_and_total_for_many():
    light = bonferroni_haircut(1.0, years=10.0, n_trials=1)
    assert light["haircut"] == pytest.approx(0.0, abs=1e-9)
    heavy = bonferroni_haircut(1.0, years=10.0, n_trials=10_000)
    assert heavy["haircut"] > 0.6
    assert heavy["sharpe_adj"] < light["sharpe_adj"]


def test_haircut_cannot_go_negative_when_nothing_survives():
    """p_adj clips at 1, which must mean 'nothing left', not a negative Sharpe."""
    h = bonferroni_haircut(0.1, years=1.0, n_trials=1_000_000)
    assert h["sharpe_adj"] == 0.0
    assert h["haircut"] == pytest.approx(1.0)


def test_smoothing_inflation_is_one_when_returns_are_independent():
    assert autocorrelation_inflation(0.0)["inflation"] == pytest.approx(1.0)


def test_positive_autocorrelation_inflates_the_reported_sharpe():
    """Stale marks flatter the manager. 0.3 is unremarkable in credit."""
    inf = autocorrelation_inflation(0.3)["inflation"]
    assert inf == pytest.approx(1.3248, abs=1e-3)   # Lo (2002), q=12, AR(1)
    assert autocorrelation_inflation(0.6)["inflation"] > inf


def test_negative_autocorrelation_deflates_it():
    assert autocorrelation_inflation(-0.3)["inflation"] < 1.0


def test_a_long_honest_record_is_established():
    """60/40 as measured in this repo: the case that SHOULD pass."""
    a = assess(TrackRecord("60/40 SPY/IEF", years=20.8, sharpe=0.75, n_trials=1))
    assert a.verdict == "ESTABLISHED"
    assert a.years_needed < a.record.years


def test_the_three_year_wonder_is_not_established():
    a = assess(TrackRecord("Fund", years=3.0, sharpe=1.2, n_trials=50))
    assert a.verdict == "NOT ESTABLISHED"
    assert a.sharpe_corrected < a.mde
    assert any("detection floor" in r for r in a.reasons)


def test_our_own_market_making_claim_is_flagged_implausible():
    """The POC has to catch the error this project actually made.

    FINDINGS 14 implied an annual Sharpe of 184-322 from a per-fill statistic.
    A tool that cannot flag its own author's worst mistake is not a product.
    """
    a = assess(TrackRecord("ATOM market making, FINDINGS 14",
                           years=0.09, sharpe=184.0, n_trials=9,
                           periods_per_year=252.0))
    assert a.verdict == "IMPLAUSIBLE"
    assert any("exceeds every reference point" in r for r in a.reasons)


def test_smoothing_is_applied_before_everything_else():
    """A smoothed claim must be judged on its de-smoothed size."""
    clean = assess(TrackRecord("A", years=10.0, sharpe=1.0, n_trials=1))
    smoothed = assess(TrackRecord("B", years=10.0, sharpe=1.0, n_trials=1,
                                  autocorr=0.4))
    assert smoothed.sharpe_corrected < clean.sharpe_corrected
    assert smoothed.years_needed > clean.years_needed
    assert any("autocorrelation" in r for r in smoothed.reasons)


def test_normal_assumption_is_declared():
    d = deflated_sharpe_from_moments(1.0, 10.0)
    assert d["assumed_normal"] is True
    d2 = deflated_sharpe_from_moments(1.0, 10.0, skew=-0.8, kurtosis=6.0)
    assert d2["assumed_normal"] is False
    assert d2["dsr"] < d["dsr"]      # left skew and fat tails both cost you


def test_short_records_refuse_rather_than_guess():
    d = deflated_sharpe_from_moments(1.0, years=1.0, periods_per_year=12.0)
    assert not np.isfinite(d["dsr"])
    assert "fewer than 20" in d["reason"]


@pytest.mark.parametrize("bad", [
    dict(years=0.0), dict(years=-1.0), dict(n_trials=0),
    dict(periods_per_year=0.0), dict(autocorr=1.0), dict(autocorr=-1.5),
])
def test_impossible_inputs_are_rejected(bad):
    kw = dict(name="x", years=5.0, sharpe=1.0)
    kw.update(bad)
    with pytest.raises(ValueError):
        TrackRecord(**kw)


def test_reference_table_is_sane():
    assert REFERENCE["Virtu, market making, at its peak"] > 10
    assert all(v > 0 for v in REFERENCE.values())


# --- section 24: the dual of the unverifiable input -------------------------

def test_the_breaking_trial_count_is_the_floor_crossing():
    """It must be exactly where the floor overtakes the claim, not near it."""
    for years, sr in [(13.7, 0.905), (66.0, 0.537), (27.0, 1.306), (5.0, 2.0)]:
        n = verify.breaking_trial_count(years, sr)
        assert n is not None and n >= 2
        below = verify.minimum_detectable_sharpe(years, n - 1, 12.0)
        at = verify.minimum_detectable_sharpe(years, n, 12.0)
        assert below <= sr < at, (years, sr, n, below, at)


def test_a_record_already_below_its_floor_has_nothing_to_break():
    """None, not 1 and not 0: there is no search to charge for."""
    assert verify.breaking_trial_count(4.8, 0.473) is None   # CTA
    assert verify.breaking_trial_count(10.0, float("nan")) is None
    assert verify.breaking_trial_count(10.0, -1.0) is None


def test_length_is_not_what_makes_a_record_robust():
    """Section 24's headline, and the reason the figure is worth printing.

    66 years of UMD break at 10 trials; 27 years of AQR TSMOM survive past
    16,000. The shorter record is three orders of magnitude more robust. An
    audit at a single trial calls both ESTABLISHED and shows the buyer the
    same word for two very different objects.
    """
    umd = verify.breaking_trial_count(66.0, 0.537)
    tsmom = verify.breaking_trial_count(27.0, 1.306)
    assert umd is not None and tsmom is not None
    assert tsmom > 1000 * umd, (umd, tsmom)
    # ...and both clear the floor at one trial, which is the point.
    assert verify.minimum_detectable_sharpe(66.0, 1, 12.0) < 0.537
    assert verify.minimum_detectable_sharpe(27.0, 1, 12.0) < 1.306


def test_the_count_rises_with_the_claim_and_with_the_span():
    """Monotone in both arguments, or the number cannot be reasoned about.

    Each input here has to clear the floor at a single trial first, or the
    answer is None and there is no count to compare. That is not a quirk to
    work around: a Sharpe of 0.8 over 10 years is already below its own floor
    of 0.89, and asking how much search it survives is the wrong question
    about it. The boundary gets its own assertions below.
    """
    counts = [verify.breaking_trial_count(20.0, s) for s in (0.9, 1.2, 1.5)]
    assert all(c is not None for c in counts), counts
    assert counts == sorted(counts) and len(set(counts)) == 3

    spans = [verify.breaking_trial_count(y, 0.8) for y in (20.0, 40.0, 80.0)]
    assert all(c is not None for c in spans), spans
    assert spans == sorted(spans) and len(set(spans)) == 3

    # The boundary itself: just under the one-trial floor there is no count,
    # just over it there is, and it is the smallest one the scale allows.
    floor = verify.minimum_detectable_sharpe(20.0, 1, 12.0)
    assert verify.breaking_trial_count(20.0, floor - 0.01) is None
    assert verify.breaking_trial_count(20.0, floor + 0.01) == 2


def test_the_search_is_capped_rather_than_unbounded():
    """A near-unbreakable record must return the limit, not loop."""
    n = verify.breaking_trial_count(100.0, 5.0, limit=1000)
    assert n == 1000
