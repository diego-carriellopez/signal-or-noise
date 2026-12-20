"""The autonomous loop: build today's book, execute it into the paper account.

One `tick` is one trading day. It charges funding on what is held, rebalances to
the weights the strategy asks for, marks the account to market and appends a
point to its equity curve. Run on a timer, it trades on its own and the curve it
produces is a forward record, not a backtest.

Two deliberate restraints:

*It trades the book exactly as the book comes.* The direction signal arrives
already shrunk to the ~27% of full size its Deflated Sharpe and SPA p-value
support, and the agent does not undo that. An autonomous loop running the
un-shrunk signal would be the audited course's mistake with better tooling.

*It refuses rather than guesses.* An empty book means a stale panel far more
often than it means a flat market, and a tick that quietly held nothing would
put a flat stretch in the record that never happened. Same for a book whose
`asof` has not moved: re-running a day would double-charge its costs.

Risk limits (signal_or_noise/risk.py) are checked after marking and before trading, so
a drawdown breach flattens in the same tick instead of one tick late. They are
calibrated to sit outside where this strategy operates -- see that module, and
scripts/risk_check.py, which asserts across the whole replay that they never
bound. A risk layer that quietly reshapes the book would turn the forward track
record into a record of some other strategy.
"""

from __future__ import annotations

import pandas as pd

from . import book as book_mod
from . import paper
from . import risk as risk_mod


class TickRefused(Exception):
    """The tick did not run, and the account is untouched."""


class AlreadyTraded(TickRefused):
    """This day is already in the account. Benign: the work is simply done.

    Kept distinct from the other refusals so a scheduler can treat a repeat run
    as success. With Persistent=true a missed timer fires on the next boot, and
    a retry of a day already traded is the system working, not failing.
    """


def tick(account: paper.Account, panel, *, top_n: int = 25, force: bool = False,
         reason: str = "scheduled", asof: pd.Timestamp | None = None,
         use_live: bool = True, mode: str = "live",
         funding_rates: dict[str, float] | None = None,
         band: float = 0.10,
         limits: risk_mod.Limits | None = None) -> dict:
    """Advance the account by one day. Returns a summary of what it did.

    With `asof` and `use_live=False` the same machinery replays a historical day
    from the cached archive -- the path the live/backtest parity test exercises.
    That is how the account gets a track record to show instead of a flat line
    at its opening balance. Replayed points are marked `mode="replay"` and stay
    distinguishable from forward ones for as long as the account exists.
    """
    equity_before = account.equity()
    bk = book_mod.build_book(panel, equity=equity_before, top_n=top_n,
                             asof=asof, use_live=use_live)
    asof = pd.Timestamp(bk.asof).strftime("%Y-%m-%d")

    if not bk.positions:
        raise TickRefused(
            f"empty book at {asof}: the panel is probably stale. "
            "Rebuild with scripts/build_panel.py; refusing to record a flat day.")
    if account.last_tick and asof <= account.last_tick and not force:
        raise AlreadyTraded(
            f"book asof {asof} is not newer than the last tick ({account.last_tick}). "
            "Nothing to do; re-running would charge the same day's costs twice.")

    limits = risk_mod.Limits() if limits is None else limits

    marks = {p.symbol: p.price for p in bk.positions if p.price and p.price > 0}
    # Refuse to size against a broken mark. `weight * equity / price` with a
    # price of zero is an unbounded position, and a backtest would never have
    # shown it because the archive has no zero closes.
    for sym in risk_mod.bad_marks({p.symbol: p.price for p in bk.positions}, limits):
        marks.pop(sym, None)
    # Offline replay gets no funding from the book (book.build_book only fetches
    # current rates when use_live=True), so the caller supplies that day's rates
    # from the archive. Without it a replayed curve omits the one cost this
    # project keeps pointing out that the course never mentions.
    rates = funding_rates if funding_rates is not None else {
        p.symbol: p.funding_daily for p in bk.positions}
    for sym, px in marks.items():
        account.marks[sym] = px

    # Days since the last tick, so interest accrues over gaps rather than
    # assuming every tick is exactly one day apart.
    gap = 1.0
    if account.last_tick:
        gap = max(1.0, (pd.Timestamp(asof) - pd.Timestamp(account.last_tick)).days or 1)
    interest = account.accrue_interest(gap)
    funding = account.charge_funding(rates, asof)

    # Size against equity *after* funding, so the book reflects the money there is.
    equity_now = account.equity()

    # ---- risk layer ----------------------------------------------------
    # Checked here, after marking but BEFORE trading, so a drawdown breach
    # flattens in the same tick rather than one tick late.
    account.high_water = max(account.high_water or 0.0, equity_now)
    newly_halted = False
    if not account.halted:
        account.halted, account.halt_reason = risk_mod.halt_check(
            equity_now, account.high_water, equity_before, limits)
        if account.halted:
            account.halted_at = asof
            newly_halted = True

    targets = {p.symbol: p.weight for p in bk.positions}
    if account.halted:
        # Flatten by asking for nothing: the close-what-is-not-in-targets loop
        # below already does exactly this, so there is one code path for exits.
        targets = {}
    targets, breaches = risk_mod.constrain(targets, limits)
    fills = []

    # Anything held but no longer in the book is closed, not left to drift.
    for sym in [s for s in account.positions if s not in targets]:
        lot = account.positions[sym]
        f = account.trade(sym, -lot.qty, account.marks.get(sym, lot.entry), asof, "exit-universe")
        if f:
            fills.append(f)

    for sym, w in targets.items():
        px = marks.get(sym)
        if not px:
            continue
        target_qty = (w * equity_now) / px
        cur_qty = account.positions.get(sym, paper.Lot()).qty
        delta = target_qty - cur_qty
        # Skip dust: a rebalance smaller than a basis point of equity costs more
        # in fees than it corrects.
        if abs(delta * px) < max(equity_now * 1e-4, 1.0):
            continue
        # No-trade band. The signal has a 30-day horizon but the loop runs
        # daily, so without this the book is rebalanced several times per signal
        # half-life and pays a fee each time for drift the signal never asked to
        # correct. Entries and exits always execute; only adjustments to an
        # existing position are banded.
        if band > 0 and cur_qty != 0 and target_qty != 0:
            if abs(delta * px) < band * max(abs(w * equity_now), 1.0):
                continue
        f = account.trade(sym, delta, px, asof, reason)
        if f:
            fills.append(f)

    equity_after = account.equity()
    account.last_tick = asof
    account.ticks += 1
    if not account.started:
        account.started = asof
    point = {
        "date": asof,
        "equity": round(equity_after, 2),
        "realised": round(account.realised, 2),
        "unrealised": round(account.unrealised(), 2),
        "gross": round(account.gross_exposure(), 2),
        "net": round(account.net_exposure(), 2),
        "funding": round(funding, 4),
        "interest": round(interest, 4),
        "trades": len(fills),
        "conviction": bk.conviction,
        "mode": mode,
        "drawdown": round(risk_mod.drawdown(equity_after, account.high_water), 4),
        "halted": account.halted,
    }
    account.history = [h for h in account.history if h["date"] != asof] + [point]
    account.history.sort(key=lambda h: h["date"])
    return {
        "asof": asof, "reason": reason, "mode": mode,
        "equity_before": round(equity_before, 2), "equity_after": round(equity_after, 2),
        "change": round(equity_after - equity_before, 2),
        "funding": round(funding, 4), "interest": round(interest, 4), "fills": fills,
        "positions": len(account.positions), "conviction": bk.conviction,
        "warnings": bk.warnings + [str(b) for b in breaches],
        "high_water": round(account.high_water, 2),
        "drawdown": round(risk_mod.drawdown(equity_after, account.high_water), 4),
        "halted": account.halted,
        "halt_reason": account.halt_reason,
        "newly_halted": newly_halted,
        "risk_breaches": [str(b) for b in breaches],
    }
