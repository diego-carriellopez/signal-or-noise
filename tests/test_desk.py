"""The supervisor's rules, pinned.

The claim the desk makes is that it will not fire an agent for being bad at
its job unless it can tell that from luck. Two things have to be true for that
claim to mean anything: the performance rule must actually be reachable (or it
is decoration), and it must refuse in the cases where the evidence is thin.
Both are tested here.
"""
import numpy as np
import pandas as pd
import pytest

from signal_or_noise import desk
from signal_or_noise.desk import FIRED_PERF, FIRED_RISK, PASS, REVIEW, Rules, Scorecard


def _card(sharpe, days, floor, name="X"):
    return Scorecard(name=name, days=days, equity=1000.0, pnl_pct=0.0,
                     win_rate=0.5, max_dd=-0.1, dd_now=float("nan"),
                     sharpe=sharpe, floor=floor,
                     resolvable=abs(sharpe) >= floor, status=PASS)


def test_risk_firing_needs_no_inference():
    """An agent can be fired for risk while its Sharpe is POSITIVE.

    This is the real behaviour seen on the live run: TREND was terminated at
    +190% P&L and Sharpe +1.13 because its drawdown from peak breached the
    limit. That is correct, and it is a different kind of decision from
    judging skill.
    """
    c = desk._decide(_card(sharpe=1.13, days=693, floor=2.41), -0.36, Rules())
    assert c.status == FIRED_RISK
    assert "risk decision" in c.reason


def test_performance_firing_is_reachable():
    """If the rule can never fire, the whole distinction is decoration."""
    c = desk._decide(_card(sharpe=-5.0, days=400, floor=3.5), -0.05, Rules())
    assert c.status == FIRED_PERF
    assert "worse than luck" in c.reason


def test_a_losing_agent_below_the_floor_is_not_fired():
    """The entire point: negative, but not distinguishable from noise."""
    c = desk._decide(_card(sharpe=-0.56, days=525, floor=3.22), -0.10, Rules())
    assert c.status == REVIEW
    assert "UNRESOLVABLE" in c.reason
    assert "firing here would be firing on noise" in c.reason.lower()


def test_short_history_blocks_a_performance_call_even_when_resolvable():
    c = desk._decide(_card(sharpe=-20.0, days=30, floor=12.0), -0.05,
                     Rules(min_days=60))
    assert c.status == REVIEW
    assert "minimum" in c.reason


def test_positive_agents_pass():
    assert desk._decide(_card(0.4, 300, 4.0), -0.05, Rules()).status == PASS


def test_risk_beats_performance_when_both_apply():
    """Ordering matters: a breach is reported as the risk decision it is."""
    c = desk._decide(_card(sharpe=-9.0, days=400, floor=3.0), -0.50, Rules())
    assert c.status == FIRED_RISK


def test_the_floor_falls_as_history_accumulates():
    floors = [desk._score("A", pd.Series(np.zeros(d) + 0.001), 1000.0, 1000.0,
                          6, Rules()).floor
              for d in (60, 250, 1000, 4000)]
    assert floors == sorted(floors, reverse=True)


def test_floor_prices_in_the_number_of_agents_reviewed():
    r = pd.Series(np.random.default_rng(0).normal(0, 0.01, 500))
    one = desk._score("A", r, 1000.0, 1000.0, 1, Rules()).floor
    six = desk._score("A", r, 1000.0, 1000.0, 6, Rules()).floor
    assert six > one          # reviewing six and firing the worst is a search


def test_a_fired_agent_stops_compounding_and_keeps_its_balance():
    idx = pd.bdate_range("2021-01-01", periods=400, tz="UTC")
    rng = np.random.default_rng(7)
    # One agent collapses immediately; the rest drift up.
    rets = pd.DataFrame({
        "DOOMED": np.r_[np.full(40, -0.02), rng.normal(0.05, 0.01, 360)],
        "FINE": rng.normal(0.001, 0.005, 400),
    }, index=idx)

    r = _run_with_returns(rets, Rules(dd_limit=-0.25, review_every=21, min_days=60))
    assert r.final["DOOMED"] == FIRED_RISK
    doomed = r.equity["DOOMED"]
    fired_at = doomed.ne(doomed.shift()).iloc[1:].idxmin()  # first flat point
    tail = doomed.loc[fired_at:]
    assert tail.nunique() == 1, "a fired agent must not keep trading"
    assert tail.iloc[-1] > 0, "its remaining balance is preserved, not zeroed"


def _run_with_returns(rets: pd.DataFrame, rules: Rules) -> desk.DeskResult:
    """Run the supervisor over a given return matrix, bypassing the signals."""
    import signal_or_noise.desk as d
    real = d.agent_returns
    try:
        d.agent_returns = lambda *a, **k: rets
        return d.run_desk(pd.DataFrame(index=rets.index), rules=rules)
    finally:
        d.agent_returns = real


def test_empty_sittings_are_not_counted_as_reviews():
    """Once everyone is fired there is nothing to sit for."""
    idx = pd.bdate_range("2021-01-01", periods=600, tz="UTC")
    rets = pd.DataFrame({"A": np.full(600, -0.01), "B": np.full(600, -0.01)},
                        index=idx)
    r = _run_with_returns(rets, Rules(dd_limit=-0.25, review_every=21))
    assert all(rv.cards for rv in r.reviews)
    assert r.summary()["scorecards"] >= len(r.reviews)


def test_summary_counts_only_performance_firings_as_skill_judgements():
    idx = pd.bdate_range("2021-01-01", periods=300, tz="UTC")
    rets = pd.DataFrame({"A": np.full(300, -0.01)}, index=idx)
    s = _run_with_returns(rets, Rules(dd_limit=-0.25)).summary()
    assert s["fired_for_risk"] == ["A"]
    assert s["fired_for_performance"] == []


def test_the_roster_is_six_agents_built_from_tested_signals():
    assert len(desk.STRATEGIES) == 6
    assert {s.name for s in desk.STRATEGIES} == {
        "TREND", "BREAKOUT", "REVERSAL", "SCALPING", "MACRO", "PASSIVE"}
    assert all(callable(s.make) for s in desk.STRATEGIES)


def test_rules_are_frozen():
    """Pre-registration: tuning after seeing the leaderboard is the failure."""
    r = Rules()
    with pytest.raises(Exception):
        r.dd_limit = -0.99


# --- the published page ------------------------------------------------------

DESK_PAGE = __import__("pathlib").Path(__file__).resolve().parent.parent / "docs" / "desk.html"


def test_the_page_states_the_limits_it_operates_under():
    """The honest framing is the product. It must not be quietly dropped.

    Rebuilding the page runs the desk six times, so this checks the claims
    rather than regenerating it. `scripts/build_desk_page.py` is the builder.
    """
    if not DESK_PAGE.exists():
        pytest.skip("docs/desk.html not built")
    html = DESK_PAGE.read_text()
    for phrase in (
        "paper desk on historical data",
        "places no orders and holds no keys",
        "needs no inference",
        "fired for performance",
    ):
        assert phrase in html, f"missing: {phrase}"


def test_the_page_does_not_claim_a_performance_firing():
    """If a rebuild ever produces one, this should fail and be re-read."""
    if not DESK_PAGE.exists():
        pytest.skip("docs/desk.html not built")
    import json
    html = DESK_PAGE.read_text()
    data = json.loads(html.split("const D = ")[1].split(";\nconst $=")[0])
    assert data["summary"]["fired_for_performance"] == []
    assert all(r["perf"] == 0 for r in data["sens"])


def test_the_card_records_the_drawdown_the_rule_actually_saw():
    """max_dd is the worst over the whole live history; dd_now is what the rule
    sees at this review. They differ, and TREND's termination is the case that
    proves it: max_dd -39.0% against -35.3% from peak at the moment of the cut.
    Publishing one while firing on the other is a contradiction on a slide."""
    c = desk._decide(_card(sharpe=1.13, days=693, floor=2.41), -0.353, Rules())
    assert c.status == FIRED_RISK
    assert c.dd_now == pytest.approx(-0.353)
    assert c.dd_now != c.max_dd
