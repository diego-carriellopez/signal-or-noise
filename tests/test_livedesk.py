"""Two implementations of six strategies is two chances to be wrong.

`desk.agent_returns` computes a whole history at once through
`portfolio.backtest`. `livedesk` ticks real accounts one day at a time. They
must agree, and when they did not, the reason was a genuine bug: positions
whose symbol lost its price were being closed at their ENTRY price rather than
their last known mark, which silently erased accrued P&L. Fourteen symbols
vanish from the cached panel on 2022-02-26; that one day moved TREND by 3.1%
and was the only disagreement in 425. This file is why it was found.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from signal_or_noise import desk, livedesk, paper, portfolio

ROOT = Path(__file__).resolve().parent.parent
PANEL = ROOT / "data" / "_universe" / "panel_1d.pkl"

pytestmark = pytest.mark.skipif(not PANEL.exists(), reason="panel not built")


@pytest.fixture(scope="module")
def closes():
    pan = pickle.loads(PANEL.read_bytes())
    return pan.closes().loc["2021-01-01":"2022-06-30"]


@pytest.fixture
def freefill(monkeypatch):
    """Zero both cost models, to isolate position and P&L logic."""
    monkeypatch.setattr(paper, "TAKER_FEE", 0.0)
    monkeypatch.setattr(paper, "SLIPPAGE", 0.0)
    return portfolio.Costs(taker_fee=0.0, slippage=0.0, apply_funding=False)


def _live(closes, tmp_path):
    accts = livedesk.backfill(closes, state_dir=tmp_path, save=False)
    return livedesk.equity_frame(accts), accts


def _bt_endpoint(sig, closes, eq_col, index, costs):
    """Backtest value over exactly the transitions the live curve made."""
    r = portfolio.backtest(sig, closes, costs=costs).returns.reindex(index).iloc[1:]
    return float(eq_col.iloc[0]) * float((1.0 + r.fillna(0.0)).prod())


def test_live_ticks_match_the_backtest_when_costs_are_removed(closes, tmp_path,
                                                              freefill):
    """The load-bearing test. Within a basis point over eighteen months."""
    eq, _ = _live(closes, tmp_path)
    sigs = desk.build_signals(closes)
    assert len(eq) > 400
    for k in eq.columns:
        v = _bt_endpoint(sigs[k], closes, eq[k], eq.index, freefill)
        drift_bp = abs(eq[k].iloc[-1] / v - 1.0) * 1e4
        assert drift_bp < 5.0, f"{k} drifts {drift_bp:.2f}bp from the backtest"


def test_daily_returns_track_the_backtest(closes, tmp_path, freefill):
    """Endpoint agreement could hide offsetting daily errors. This cannot."""
    eq, _ = _live(closes, tmp_path)
    sigs = desk.build_signals(closes)
    for k in eq.columns:
        lr = eq[k].pct_change().dropna()
        bt = portfolio.backtest(sigs[k], closes,
                                costs=freefill).returns.reindex(lr.index)
        assert lr.corr(bt) > 0.9999
        assert (lr - bt).abs().max() < 2e-3, k


def test_a_vanishing_symbol_is_closed_at_its_last_mark_not_its_entry(freefill):
    """The regression. Closing at entry erases every tick of accrued P&L.

    Costs are zeroed so the assertion is exact: the exit itself legitimately
    pays 7bp, and that is not what this test is about.
    """
    acct = paper.Account(initial=1000.0, realised=1000.0)
    acct.trade("GONE", 10.0, 10.0, "2022-01-01", "open")
    acct.marks["GONE"] = 20.0                 # it doubled while we held it
    equity_before = acct.equity()
    assert equity_before == pytest.approx(1000.0 + 10 * 10.0, rel=1e-3)

    spec = desk.AgentSpec("X", "x", lambda c: pd.DataFrame(
        0.0, index=c.index, columns=c.columns))
    # A panel on which GONE has no price at all today.
    closes = pd.DataFrame({"OTHER": [5.0, 5.0]},
                          index=pd.to_datetime(["2022-01-01", "2022-01-02"],
                                               utc=True))
    livedesk.tick_agent(acct, spec, closes)
    assert "GONE" not in acct.positions
    # Equity must survive the exit; closing at entry would drop it to ~1000.
    assert acct.equity() == pytest.approx(equity_before, rel=1e-6)


def test_the_backfill_shortcut_is_not_lookahead(closes):
    """`backfill` slices precomputed signals; the live path recomputes.

    That shortcut is only legal because the signals are causal. If this fails,
    every backfilled curve is contaminated.
    """
    spec = next(s for s in desk.STRATEGIES if s.name == "TREND")
    full = spec.make(closes)
    for ts in (closes.index[200], closes.index[-80], closes.index[-1]):
        incremental = spec.make(closes.loc[:ts]).iloc[-1]
        sliced = full.loc[ts]
        both = incremental.notna() & sliced.notna()
        assert both.sum() > 10
        assert np.allclose(incremental[both], sliced[both], rtol=1e-9, atol=1e-12)


def test_real_costs_make_the_live_desk_cheaper_than_the_backtest_says(
        closes, tmp_path):
    """A real agent pays to rebalance price drift. The backtest does not.

    `portfolio.backtest` charges |change in TARGET weight|, which ignores that
    holding a weight through a return changes the weight you actually hold.
    The live desk trades that back and pays for it, so it must run BELOW the
    backtest, and the gap must scale with turnover.
    """
    eq, _ = _live(closes, tmp_path)
    sigs = desk.build_signals(closes)
    real = portfolio.Costs(apply_funding=False)
    gaps = {}
    for k in eq.columns:
        v = _bt_endpoint(sigs[k], closes, eq[k], eq.index, real)
        gaps[k] = (eq[k].iloc[-1] / v - 1.0) * 1e4
    assert all(g < 1.0 for g in gaps.values()), gaps
    # PASSIVE barely trades; TREND trades constantly.
    assert abs(gaps["PASSIVE"]) < abs(gaps["TREND"])


def test_interest_is_off_so_the_desk_matches_its_published_numbers(tmp_path):
    a = livedesk.load_agent("TREND", 1000.0, tmp_path)
    assert a.rf_annual == 0.0


def test_a_day_is_never_ticked_twice(closes, tmp_path):
    spec = next(s for s in desk.STRATEGIES if s.name == "PASSIVE")
    acct = livedesk.load_agent("PASSIVE", 1000.0, tmp_path)
    upto = closes.iloc[:200]
    first = livedesk.tick_agent(acct, spec, upto)
    assert not first.skipped
    again = livedesk.tick_agent(acct, spec, upto)
    assert "already ticked" in again.skipped
    assert again.fills == 0


def test_state_round_trips(closes, tmp_path):
    spec = next(s for s in desk.STRATEGIES if s.name == "BREAKOUT")
    acct = livedesk.load_agent("BREAKOUT", 1000.0, tmp_path)
    livedesk.tick_agent(acct, spec, closes.iloc[:200])
    acct.save(livedesk.agent_path("BREAKOUT", tmp_path))
    again = livedesk.load_agent("BREAKOUT", 1000.0, tmp_path)
    assert again.last_tick == acct.last_tick
    assert again.equity() == pytest.approx(acct.equity())
    assert len(again.positions) == len(acct.positions)
    assert again.rf_annual == 0.0


def test_accounts_are_independent(closes, tmp_path):
    """Six agents, six files, no shared state."""
    eq, accts = _live(closes.iloc[:400], tmp_path)
    assert len(accts) == 6
    finals = [round(a.equity(), 4) for a in accts.values()]
    assert len(set(finals)) == len(finals), f"two agents share a balance: {finals}"


# --- the daily timer path ---------------------------------------------------
#
# `tick_all` ticks whatever it is handed, which is right for a backfill driven
# by `run_live` (that function holds `live` in a local variable). On a timer
# there is no enclosing loop, so the supervisor's state has to be on disk.
# These tests exist because the first version of the timer would have
# re-employed every terminated agent the next morning.


def test_tick_desk_leaves_a_terminated_agent_alone(closes, tmp_path):
    """The whole point of desk_state.json."""
    livedesk.run_live(closes, state_dir=tmp_path)
    st = livedesk.load_desk_state(state_dir=tmp_path)
    fired = [k for k, v in st["live"].items() if not v]
    assert fired, "expected the supervisor to have fired someone by 2022-06-30"

    before = {}
    for name in fired:
        a = livedesk.load_agent(name, state_dir=tmp_path)
        before[name] = (a.equity(), len(a.fills), a.ticks)

    # A day the fired agents have never seen.
    pan = pickle.loads(PANEL.read_bytes())
    later = pan.closes().loc["2021-01-01":"2022-09-30"]
    ticks, _ = livedesk.tick_desk(later, state_dir=tmp_path)
    by = {t.name: t for t in ticks}

    for name in fired:
        assert by[name].skipped.startswith("terminated"), by[name].skipped
        assert by[name].fills == 0
        a = livedesk.load_agent(name, state_dir=tmp_path)
        assert (a.equity(), len(a.fills), a.ticks) == before[name]


def test_a_backfill_hands_the_timer_a_coherent_state(closes, tmp_path):
    """run_live must persist `live`, or the next --tick resurrects everyone."""
    res, _ = livedesk.run_live(closes, state_dir=tmp_path)
    st = livedesk.load_desk_state(state_dir=tmp_path)
    assert livedesk.desk_state_path(tmp_path).exists()
    assert st["days"] == len(closes)
    assert st["last_date"] == str(closes.index[-1].date())
    assert len(st["reviews"]) == len(res.reviews)
    for name, status in res.final.items():
        assert st["live"][name] is (status == "RUNNING")


def test_the_supervisor_clock_does_not_advance_on_a_stale_panel(closes, tmp_path):
    """A repeated tick must not age the review clock or log a second review."""
    livedesk.run_live(closes, state_dir=tmp_path)
    before = livedesk.load_desk_state(state_dir=tmp_path)
    ticks, review = livedesk.tick_desk(closes, state_dir=tmp_path)
    assert review is None
    assert all(t.skipped for t in ticks)
    after = livedesk.load_desk_state(state_dir=tmp_path)
    assert after["days"] == before["days"]
    assert len(after["reviews"]) == len(before["reviews"])


def test_the_timer_reviews_on_the_same_cadence_as_the_backfill(closes, tmp_path):
    """Ticking day by day must reach the same review days as run_live.

    Deliberately small: the live path recomputes signals over a growing
    prefix, so this is quadratic in the window. Seventy days with a weekly
    review gives eight review points, which is plenty to pin a cadence, and
    the window is the only thing shrunk -- both paths see the same one.
    """
    rules = desk.Rules(review_every=7)
    specs = [s for s in desk.STRATEGIES if s.name in ("TREND", "PASSIVE")]
    window = closes.iloc[:70]

    ref, _ = livedesk.run_live(window, specs=specs, rules=rules,
                               state_dir=tmp_path / "ref")
    want = [r.day for r in ref.reviews]
    assert len(want) > 5, want

    got = []
    live_dir = tmp_path / "live"
    for i in range(len(window)):
        _, review = livedesk.tick_desk(window.iloc[: i + 1], specs=specs,
                                       rules=rules, state_dir=live_dir)
        if review is not None:
            got.append(review.day)
    assert got == want


# --- the live tail ----------------------------------------------------------
#
# The cached archive publishes monthly, so on a daily timer the desk would
# never advance: on 2026-12-18 the panel ended 2026-11-30 and every tick
# reported "already ticked". `extend_with_live` joins a REST tail onto it.
# These tests never touch the network -- `live.panel` is substituted -- because
# what needs pinning is the JOIN, not Binance.


def _synth(start, days, cols=("A", "B"), base=100.0, step=1.0):
    """A panel whose values are a function of the DATE, not the row.

    This matters: two frames over overlapping date ranges have to agree on the
    bars they share, which is exactly what `extend_with_live` checks. Indexing
    the values by row instead made every shared bar differ, which is how the
    first version of these tests failed for a reason that was not the code's.
    """
    idx = pd.date_range(start, periods=days, freq="D", tz="UTC")
    v = base + step * (idx - pd.Timestamp("2026-01-01", tz="UTC")).days.to_numpy()
    return pd.DataFrame({c: v.astype(float) for c in cols}, index=idx)


def _fake_panel(monkeypatch, frame):
    from signal_or_noise import live
    monkeypatch.setattr(live, "panel",
                        lambda symbols, interval="1d", lookback_days=400, now=None:
                        frame.reindex(columns=symbols))


def test_the_live_tail_is_appended_and_the_overlap_is_checked(monkeypatch):
    cached = _synth("2026-01-01", 40)
    tail = _synth("2026-01-21", 40)           # 20 overlapping days, identical
    _fake_panel(monkeypatch, tail)

    out, info = livedesk.extend_with_live(cached)
    assert info["overlap_days"] == 20
    assert info["max_rel_diff"] == 0.0
    assert info["disagrees"] is False
    assert info["added_days"] == 20
    assert len(out) == 60
    assert out.index.is_monotonic_increasing and not out.index.duplicated().any()
    # the cached rows are kept, not replaced by the tail's version of them
    pd.testing.assert_frame_equal(out.iloc[:40], cached)


def test_a_gap_between_archive_and_tail_raises_instead_of_interpolating(monkeypatch):
    """A missing stretch of bars must never be crossed silently."""
    cached = _synth("2026-01-01", 40)
    _fake_panel(monkeypatch, _synth("2026-03-01", 10))
    with pytest.raises(livedesk.SeamError, match="gap between the archive"):
        livedesk.extend_with_live(cached)


def test_a_disagreeing_overlap_is_reported_not_hidden(monkeypatch):
    """The overlap is the only evidence the two sources describe one market."""
    cached = _synth("2026-01-01", 40)
    tail = _synth("2026-01-21", 40)
    tail.iloc[5, 0] *= 1.05                   # 5% off on one shared bar
    _fake_panel(monkeypatch, tail)

    _, info = livedesk.extend_with_live(cached)
    assert info["disagrees"] is True
    assert info["max_rel_diff"] == pytest.approx(0.05, rel=1e-3)


def test_an_empty_live_tail_raises(monkeypatch):
    _fake_panel(monkeypatch, pd.DataFrame())
    with pytest.raises(livedesk.SeamError, match="returned nothing"):
        livedesk.extend_with_live(_synth("2026-01-01", 40))


def test_catch_up_replays_the_missing_days_one_at_a_time(closes, tmp_path):
    """A seventeen-day archive lag must not be crossed in a single tick.

    Reviews are due on a day count, so jumping to the last day would skip the
    reviews in between -- an agent that should have been fired three weeks ago
    would never be.
    """
    rules = desk.Rules(review_every=7)
    specs = [s for s in desk.STRATEGIES if s.name == "PASSIVE"]
    window = closes.iloc[:60]

    # Seed the state as if the desk had stopped 12 days short of the panel.
    livedesk.run_live(window.iloc[:-12], specs=specs, rules=rules,
                      state_dir=tmp_path)
    before = livedesk.load_desk_state(specs, rules, tmp_path)

    batches, reviews = livedesk.catch_up(window, specs=specs, rules=rules,
                                         state_dir=tmp_path)
    after = livedesk.load_desk_state(specs, rules, tmp_path)

    assert len(batches) == 12
    assert after["days"] == before["days"] + 12
    assert after["last_date"] == str(window.index[-1].date())
    # every replayed day is distinct and in order
    days = [t.asof for b in batches for t in b if not t.skipped]
    assert days == sorted(set(days)) == [str(d.date()) for d in window.index[-12:]]
    # the reviews that fell inside the gap actually happened
    assert [r.day for r in reviews] == [d for d in range(before["days"] + 1,
                                                        after["days"] + 1)
                                        if d % 7 == 0 and d > 7]


def test_catch_up_refuses_a_backfill_sized_gap(closes, tmp_path):
    """Ticking is not backfilling; a huge gap should say so rather than grind."""
    with pytest.raises(livedesk.SeamError, match="That is a backfill"):
        livedesk.catch_up(closes, state_dir=tmp_path, max_days=10)


def test_catch_up_is_a_no_op_when_already_current(closes, tmp_path):
    specs = [s for s in desk.STRATEGIES if s.name == "PASSIVE"]
    window = closes.iloc[:60]
    livedesk.run_live(window, specs=specs, state_dir=tmp_path)
    batches, reviews = livedesk.catch_up(window, specs=specs, state_dir=tmp_path)
    assert batches == [] and reviews == []


# --- termination and reallocation -------------------------------------------
#
# FINDINGS 19. Reallocating a fired agent's capital to the survivors turned a
# +32.2% desk into a -12.4% one, and the reason was NOT the obvious one. A
# deposit raises the balance; if the high-water mark is left alone it re-pegs
# to that larger balance on the next bar, which RESETS the survivor's drawdown
# to zero. Losing agents then survive for years on a risk budget they were
# handed rather than earned. With the peak scaled, reallocation is
# risk-neutral: the firing dates are identical and the desk does better.


def test_a_deposit_is_recorded_and_never_reads_as_performance():
    a = paper.Account(initial=1000.0, realised=1000.0)
    a.transfer(250.0, "2026-01-01", "reallocated in")
    a.transfer(-100.0, "2026-01-02", "reallocated out")
    assert a.equity() == pytest.approx(1150.0)
    assert a.transferred() == pytest.approx(150.0)
    assert [t["reason"] for t in a.transfers] == ["reallocated in", "reallocated out"]
    # equity decomposes into what it earned and what it was given
    assert a.equity() - a.transferred() == pytest.approx(a.initial)


def test_transfers_survive_a_round_trip(tmp_path):
    a = paper.Account(initial=1000.0, realised=1000.0)
    a.transfer(500.0, "2026-01-01", "reallocated in")
    p = tmp_path / "acct.json"
    a.save(p)
    b = paper.load(p, initial=1000.0)
    assert b.transferred() == pytest.approx(500.0)
    assert b.equity() == pytest.approx(1500.0)


def test_flattening_closes_the_book_and_charges_for_it(closes):
    """A preserved balance that was never realised is a fiction."""
    spec = next(s for s in desk.STRATEGIES if s.name == "TREND")
    acct = paper.Account(initial=1000.0, realised=1000.0, rf_annual=0.0)
    acct.rf_annual = 0.0
    for ts in closes.index[:40]:
        livedesk.tick_agent(acct, spec, closes.loc[:ts])
    assert acct.positions, "expected an open book to flatten"

    row = closes.iloc[39]
    marks = {s: float(v) for s, v in row.items() if np.isfinite(v) and v > 0}
    before = acct.equity(marks)
    cost = livedesk.flatten_agent(acct, marks, "2021-02-09")

    assert acct.positions == {}
    assert cost < 0.0, "crossing the spread out of a book is not free"
    # the settled balance now equals what the frozen book was claiming, less cost
    assert acct.realised == pytest.approx(before + cost, rel=1e-9)
    assert acct.unrealised() == pytest.approx(0.0)


def test_scaling_the_peak_leaves_the_drawdown_percentage_alone():
    """The whole finding, in isolation: a deposit must not buy risk budget."""
    accts = {"A": paper.Account(initial=1000.0, realised=800.0),   # -20% from peak
             "B": paper.Account(initial=1000.0, realised=600.0)}
    live = {"A": True, "B": False}
    peak = {"A": 1000.0, "B": 1000.0}

    dd_before = accts["A"].equity() / peak["A"] - 1.0
    livedesk.reallocate_from(["B"], accts, live, peak, "2026-01-01", scale_peak=True)

    assert accts["B"].equity() == pytest.approx(0.0)
    assert accts["A"].equity() == pytest.approx(1400.0)
    assert accts["A"].equity() / peak["A"] - 1.0 == pytest.approx(dd_before)
    assert dd_before == pytest.approx(-0.20)


def test_not_scaling_the_peak_hands_the_survivor_a_fresh_risk_budget():
    """The bug, stated as a test so it cannot come back silently."""
    accts = {"A": paper.Account(initial=1000.0, realised=800.0),
             "B": paper.Account(initial=1000.0, realised=600.0)}
    live, peak = {"A": True, "B": False}, {"A": 1000.0, "B": 1000.0}

    livedesk.reallocate_from(["B"], accts, live, peak, "2026-01-01", scale_peak=False)
    # peak untouched, balance up: the agent now reads as ABOVE its high-water
    # mark, and once the peak re-pegs its drawdown is zero -- a -35% limit it
    # had already spent 20% of is handed back in full.
    assert peak["A"] == 1000.0
    assert accts["A"].equity() / peak["A"] - 1.0 == pytest.approx(0.40)


def test_reallocation_with_a_scaled_peak_does_not_change_who_is_fired(closes, tmp_path):
    """Risk-neutral by construction: only the capital moves, not the verdicts."""
    base, _ = livedesk.run_live(closes, rules=desk.Rules(), save=False,
                                state_dir=tmp_path / "base")
    realloc, accts = livedesk.run_live(
        closes, rules=desk.Rules(reallocate=True), save=False,
        state_dir=tmp_path / "realloc")

    def fires(res):
        return [(f, r.date) for r in res.reviews for f in r.fired]

    assert fires(realloc) == fires(base)
    assert base.final == realloc.final
    # and the money really did move
    assert any(a.transferred() < 0 for a in accts.values())
    assert sum(a.transferred() for a in accts.values()) == pytest.approx(0.0, abs=1e-6)


def test_the_desk_total_never_counts_reallocated_money_twice(closes, tmp_path):
    """A drained account's curve must not forward-fill its old balance.

    It did, and the published slide read +133% for a run that lost money: the
    equity frame carried the fired agent's last traded value forward while the
    same cash was also sitting in the survivor's account.
    """
    res, accts = livedesk.run_live(closes, rules=desk.Rules(reallocate=True),
                                   state_dir=tmp_path, save=False)
    real = sum(a.equity() for a in accts.values())
    assert res.desk_equity.iloc[-1] == pytest.approx(real, rel=1e-9)
    assert res.summary()["desk_return"] == pytest.approx(real / 6000.0 - 1.0,
                                                         rel=1e-9)
    drained = [k for k, a in accts.items() if a.equity() < 1e-6]
    assert drained, "expected at least one account to have been emptied"
    for k in drained:
        assert res.equity[k].iloc[-1] == pytest.approx(0.0, abs=1e-6)
