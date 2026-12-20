"""Layer 6: limits and the kill switch.

A risk layer is only useful in the cases nobody exercises by hand -- a broken
mark, a runaway position, a loss big enough that the system should stop
trading itself. These tests are those cases.
"""

import json

import pytest

from signal_or_noise import paper, risk


def test_gross_is_the_binding_guarantee():
    """Net reduction can push gross back up, so gross is enforced last. If the
    order were reversed the gross cap could be violated after a net fix."""
    L = risk.Limits(max_position=1.0, max_gross=0.5, max_net=0.1)
    w, _ = risk.constrain({f"S{i}": 0.2 for i in range(10)}, L)
    assert sum(abs(v) for v in w.values()) <= L.max_gross + 1e-12
    assert abs(sum(w.values())) <= L.max_net + 1e-9


def test_per_position_clip_preserves_sign():
    L = risk.Limits(max_position=0.1)
    w, b = risk.constrain({"A": 0.4, "B": -0.4, "C": 0.05}, L)
    assert w["A"] == pytest.approx(0.1)
    assert w["B"] == pytest.approx(-0.1), "a short must stay short"
    assert w["C"] == pytest.approx(0.05), "an inside position is untouched"
    assert len(b) == 2


def test_limits_none_never_binds():
    """Needed to reproduce a record made before this layer existed."""
    targets = {"A": 5.0, "B": -7.0}
    w, b = risk.constrain(targets, risk.NONE)
    assert w == targets and b == []


def test_bad_marks_rejects_unusable_prices():
    """weight * equity / price with price 0 is an unbounded position."""
    L = risk.Limits()
    bad = risk.bad_marks({"ok": 10.0, "zero": 0.0, "neg": -3.0,
                          "nan": float("nan"), "none": None}, L)
    assert set(bad) == {"zero", "neg", "nan", "none"}
    assert "ok" not in bad


def test_drawdown_is_zero_at_a_new_high():
    assert risk.drawdown(120.0, 100.0) == 0.0
    assert risk.drawdown(90.0, 100.0) == pytest.approx(-0.1)
    assert risk.drawdown(100.0, 0.0) == 0.0, "no high-water mark yet"


def test_halt_triggers_on_cumulative_and_on_single_day():
    L = risk.Limits(halt_drawdown=0.25, max_daily_loss=0.10)
    assert risk.halt_check(74.0, 100.0, 75.0, L)[0], "cumulative drawdown"
    assert risk.halt_check(89.0, 100.0, 100.0, L)[0], "single-day loss"
    assert not risk.halt_check(80.0, 100.0, 80.5, L)[0], "inside both limits"


def test_halt_reason_names_the_rule_and_the_numbers():
    """A halt the operator cannot diagnose is a halt they will clear blindly."""
    halted, why = risk.halt_check(70.0, 100.0, 71.0, risk.Limits())
    assert halted
    assert "drawdown" in why and "100" in why.replace(",", "")


def test_halt_state_survives_a_save_and_load(tmp_path):
    """A kill switch that forgets it fired on restart is not a kill switch."""
    p = tmp_path / "acct.json"
    a = paper.Account(initial=1000.0, realised=1000.0)
    a.halted, a.halt_reason, a.halted_at = True, "drawdown -30%", "2026-01-01"
    a.high_water = 1500.0
    a.save(p)
    b = paper.load(p)
    assert b.halted and b.halt_reason == "drawdown -30%" and b.halted_at == "2026-01-01"
    assert b.high_water == 1500.0


def test_account_loads_despite_unknown_fields(tmp_path):
    """The live account is the only out-of-sample evidence here; a schema
    change must not be able to destroy it."""
    p = tmp_path / "acct.json"
    a = paper.Account(initial=1000.0, realised=1000.0)
    d = a.as_dict()
    d["field_from_a_future_version"] = {"nested": 1}
    p.write_text(json.dumps(d), encoding="utf-8")
    loaded = paper.load(p)
    assert loaded.initial == 1000.0


def test_empty_targets_constrain_cleanly():
    """A halted tick asks for nothing; that must not divide by zero."""
    w, b = risk.constrain({}, risk.Limits())
    assert w == {} and b == []
