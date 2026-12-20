"""Layer 6: position limits and a drawdown kill switch.

Why this exists at all
----------------------
FINDINGS.md section 2 measured where this strategy's money goes, and none of the
answers were "the signal was wrong in an interesting way". Costs took 48% of
gross edge; idle cash gave up 3.13%/yr. What was missing entirely was anything
that stops a loss. A backtest cannot lose more than it loses; a live loop with a
bug, a stale panel, or a bad mark can.

So this layer does not try to improve returns. It bounds the damage from the
system being WRONG -- about a price, about the data, or about itself.

Designed to be non-binding on the current strategy
--------------------------------------------------
The live account has a forward track record going. If adding risk limits
silently changed the book, that record would quietly become a record of a
different strategy, and the one genuinely out-of-sample thing this project owns
would be worthless.

The defaults must therefore sit outside where the strategy actually operates.
Getting that right needed a measurement, not an assumption. My first attempt set
max_position to 0.15 on the reasoning that 25 equally weighted names are 4%
each, and scripts/risk_check.py immediately failed: the book is
CONVICTION-weighted, and in October 2026 it held 15.3% of equity in TRXUSDT.

Measured over 153 weekly books, 2024-01-01 to 2026-11-30:

    mean |weight|     0.0109              (not 0.04 -- I was wrong)
    max  |weight|     p50 0.0512, p95 0.1035, max 0.1655
    gross exposure    0.2736, essentially constant
    |net| exposure    max 0.2808
    worst drawdown    -0.1067
    worst single day  -0.0345

A single name can carry fifteen times the average weight. So the limits below
are set above the observed maxima with real headroom, and every one is a circuit
breaker rather than a control input. `scripts/risk_check.py` replays the whole
history and exits non-zero if any of them ever binds -- if that fails, the
limits are shaping the book and the claim in this docstring is false.

The halt is sticky on purpose
-----------------------------
A drawdown halt that clears itself on the next tick is not a kill switch, it is
a one-day pause. Once tripped it persists in the account file, survives restart,
and requires `scripts/run_agent.py --resume-trading` to clear. An automated
system that can silently un-halt itself after losing a quarter of its capital is
the thing this is supposed to prevent.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Limits:
    """Hard bounds. Breaching one is an error in the system, not a signal."""
    # Each is above the measured maximum (see module docstring) with headroom.
    max_position: float = 0.25      # |weight| per symbol; observed max 0.166
    max_gross: float = 1.00         # sum of |weights|; observed 0.274
    max_net: float = 0.50           # |sum of weights|; observed max 0.281
    halt_drawdown: float = 0.25     # from high-water mark; observed worst 0.107
    max_daily_loss: float = 0.10    # single tick; observed worst 0.035
    min_price: float = 1e-9         # a non-positive mark is bad data, not a price


NONE = Limits(max_position=1e9, max_gross=1e9, max_net=1e9,
              halt_drawdown=1.0, max_daily_loss=1.0)
"""Limits that cannot bind. For reproducing a record made before this layer."""


@dataclass
class Breach:
    rule: str
    detail: str
    before: float
    after: float

    def __str__(self) -> str:
        return f"{self.rule}: {self.detail} ({self.before:.4f} -> {self.after:.4f})"


def constrain(targets: dict[str, float], limits: Limits) -> tuple[dict[str, float], list[Breach]]:
    """Clip target weights into the limits. Returns (weights, what was changed).

    Order matters and is fixed: per-position first, then net, then gross. Doing
    gross before net lets a net reduction push gross back over the cap, so gross
    is enforced last and is therefore the one guarantee that always holds.
    """
    w = dict(targets)
    breaches: list[Breach] = []

    # 1. per-symbol concentration
    for sym, v in list(w.items()):
        if abs(v) > limits.max_position:
            w[sym] = limits.max_position * (1.0 if v > 0 else -1.0)
            breaches.append(Breach("max_position", sym, v, w[sym]))

    # 2. net exposure: scale down whichever side the imbalance is on
    net = sum(w.values())
    if abs(net) > limits.max_net:
        side = 1.0 if net > 0 else -1.0
        same = {s: v for s, v in w.items() if v * side > 0}
        total_same = sum(abs(v) for v in same.values())
        excess = abs(net) - limits.max_net
        if total_same > 0:
            k = max(0.0, 1.0 - excess / total_same)
            for s in same:
                w[s] *= k
            breaches.append(Breach("max_net", f"scaled {len(same)} positions by {k:.3f}",
                                   net, sum(w.values())))

    # 3. gross exposure, enforced last so it is the binding guarantee
    gross = sum(abs(v) for v in w.values())
    if gross > limits.max_gross:
        k = limits.max_gross / gross
        for s in w:
            w[s] *= k
        breaches.append(Breach("max_gross", f"scaled all by {k:.3f}",
                               gross, sum(abs(v) for v in w.values())))

    return w, breaches


def bad_marks(marks: dict[str, float], limits: Limits) -> list[str]:
    """Symbols whose mark is not a usable price.

    A zero or negative mark is not a cheap asset, it is broken data, and sizing
    `weight * equity / price` against it produces an unbounded position.
    """
    return [s for s, p in marks.items()
            if p is None or not (p > limits.min_price) or p != p]


def drawdown(equity: float, high_water: float) -> float:
    """Current drawdown as a negative fraction. 0.0 at a new high."""
    if high_water <= 0:
        return 0.0
    return min(0.0, equity / high_water - 1.0)


def halt_check(equity: float, high_water: float, equity_before: float,
               limits: Limits) -> tuple[bool, str]:
    """Should trading stop? (halted, reason).

    Two independent triggers: cumulative drawdown from the high-water mark, and
    a single-tick loss. The second catches a fast failure that the first would
    only notice after it had finished.
    """
    dd = drawdown(equity, high_water)
    if dd <= -limits.halt_drawdown:
        return True, (f"drawdown {dd*100:.1f}% breached the "
                      f"{limits.halt_drawdown*100:.0f}% limit "
                      f"(equity {equity:,.2f} vs high water {high_water:,.2f})")
    if equity_before > 0:
        day = equity / equity_before - 1.0
        if day <= -limits.max_daily_loss:
            return True, (f"single-tick loss {day*100:.1f}% breached the "
                          f"{limits.max_daily_loss*100:.0f}% limit")
    return False, ""
