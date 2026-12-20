"""A simulated margin account that holds positions and executes its own trades.

This is the piece that makes the project an autonomous *simulator* rather than a
decision aid. Everything else here tells you what it would hold; this carries an
account forward: positions survive from one day to the next, a rebalance emits
fills at a worse price than the mark, fees and funding are charged to equity, and
the resulting curve is a record of what the strategy did rather than what it
recommended.

**It is paper. There is no broker, no API key, no order.** A "fill" here is an
arithmetic operation on a JSON file. The cost model is deliberately the same one
`portfolio.backtest` charges -- a 0.05% taker fee and 0.02% slippage on the
notional actually traded, funding on the notional actually held -- so that this
forward record and the backtest it came from remain comparable. A live curve that
quietly omitted costs would look better than its own backtest for no reason but
the omission.

Accounting is mark-to-market, which is the honest model for perpetuals: `realised`
is the settled balance, open positions carry an average entry, and equity is
`realised + unrealised`. Reducing or flipping a position settles its share of the
P&L into `realised`. Cash is not modelled as a separate pot because for a
margin-traded perp it is not one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import pandas as pd

STATE = Path(__file__).resolve().parent.parent / "data" / "paper_account.json"

TAKER_FEE = 0.0005    # matches portfolio.CostModel
SLIPPAGE = 0.0002

# Collateral not posted as margin earns the short rate. Leaving it at zero --
# which is what every result here did before this was added -- is not neutral,
# it is a silent short position in cash: the strategy runs ~27% gross exposure,
# so roughly three quarters of the account was earning nothing in a world where
# T-bills pay over 4%. That omission was larger than the measured edge.
#
# Conservative on purpose: only the portion *beyond* gross notional earns, so a
# fully-invested book earns nothing extra and leverage is never subsidised.
RF_ANNUAL = 0.043     # 3-month T-bill, Dec 2026


@dataclass
class Lot:
    qty: float = 0.0      # signed: negative is short
    entry: float = 0.0    # average entry price


@dataclass
class Account:
    initial: float = 10_000.0
    realised: float = 10_000.0          # settled balance, before open P&L
    started: str = ""
    last_tick: str = ""
    positions: dict[str, Lot] = field(default_factory=dict)
    marks: dict[str, float] = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)
    fills: list[dict] = field(default_factory=list)
    fees_paid: float = 0.0
    funding_paid: float = 0.0
    interest_earned: float = 0.0
    # Cash moved in or out that is NOT a trade and NOT a gain. Recorded so that
    # equity can always be decomposed into "what it earned" and "what it was
    # given" -- a balance that grew by deposit must never read as performance.
    transfers: list[dict] = field(default_factory=list)
    rf_annual: float = RF_ANNUAL      # stored, so an old curve stays readable
    # Per-account cost overrides, so a cost-sensitivity curve is a first-class
    # measurement rather than a monkeypatch of module state. `None` means 'use
    # the module default, read at fill time' -- deliberately not 'copy the
    # default now', because tests/test_livedesk.py zeroes both globals to prove
    # the live replay matches portfolio.backtest, and an account that captured
    # the rate at construction would quietly ignore that and make the parity
    # test compare two different cost models.
    taker_fee: float | None = None
    slippage: float | None = None
    ticks: int = 0

    @property
    def costs(self) -> tuple[float, float]:
        """(taker fee, slippage) actually in force for this account."""
        return (TAKER_FEE if self.taker_fee is None else self.taker_fee,
                SLIPPAGE if self.slippage is None else self.slippage)

    # ---- risk state (signal_or_noise/risk.py) ---------------------------------
    # Persisted, because a kill switch that forgets it fired on restart is not
    # a kill switch. Cleared only by run_agent.py --resume-trading.
    high_water: float = 0.0
    halted: bool = False
    halt_reason: str = ""
    halted_at: str = ""

    # ---- valuation -----------------------------------------------------
    def unrealised(self, marks: dict[str, float] | None = None) -> float:
        m = marks or self.marks
        return sum(l.qty * (m.get(s, l.entry) - l.entry) for s, l in self.positions.items())

    def equity(self, marks: dict[str, float] | None = None) -> float:
        return self.realised + self.unrealised(marks)

    def gross_exposure(self, marks: dict[str, float] | None = None) -> float:
        m = marks or self.marks
        return sum(abs(l.qty) * m.get(s, l.entry) for s, l in self.positions.items())

    def net_exposure(self, marks: dict[str, float] | None = None) -> float:
        m = marks or self.marks
        return sum(l.qty * m.get(s, l.entry) for s, l in self.positions.items())

    # ---- execution -----------------------------------------------------
    def trade(self, symbol: str, delta_qty: float, mark: float, ts: str, reason: str) -> dict | None:
        """Execute a change in position, settling realised P&L on any reduction.

        Fills cross the spread: a buy pays above the mark, a sell receives below
        it. Both the fee and the slippage are charged, because a simulator that
        fills at the mark is just a backtest with extra steps.
        """
        if abs(delta_qty * mark) < 1e-9 or mark <= 0:
            return None
        lot = self.positions.get(symbol, Lot())
        side = "buy" if delta_qty > 0 else "sell"
        fee_rate, slip = self.costs
        fill = mark * (1 + slip) if delta_qty > 0 else mark * (1 - slip)
        notional = abs(delta_qty) * fill
        fee = notional * fee_rate
        self.realised -= fee
        self.fees_paid += fee

        new_qty = lot.qty + delta_qty
        if lot.qty != 0 and (delta_qty * lot.qty) < 0:
            # Reducing, closing or flipping: settle the closed portion.
            closed = min(abs(delta_qty), abs(lot.qty))
            self.realised += closed * (fill - lot.entry) * (1 if lot.qty > 0 else -1)
            if abs(new_qty) < 1e-12:
                new_qty, lot.entry = 0.0, 0.0
            elif (new_qty * lot.qty) < 0:
                lot.entry = fill          # flipped: the remainder is a fresh position
        elif new_qty != 0:
            # Adding in the same direction: weighted-average entry.
            lot.entry = (abs(lot.qty) * lot.entry + abs(delta_qty) * fill) / abs(new_qty)

        lot.qty = new_qty
        if abs(lot.qty) < 1e-12:
            self.positions.pop(symbol, None)
        else:
            self.positions[symbol] = lot
        self.marks[symbol] = mark

        rec = {"ts": ts, "symbol": symbol, "side": side, "qty": round(abs(delta_qty), 10),
               "price": round(fill, 8), "mark": round(mark, 8),
               "notional": round(notional, 2), "fee": round(fee, 4), "reason": reason}
        self.fills.append(rec)
        return rec

    def transfer(self, amount: float, ts: str, reason: str) -> dict:
        """Move cash in (+) or out (-). Not a trade, not P&L, not free.

        This exists so a supervisor can reallocate a terminated agent's balance
        without reaching into `realised` behind the accounting's back. Every
        move is recorded, because the one thing an equity curve must never do
        is show a deposit as a return.
        """
        self.realised += float(amount)
        # The amount is stored UNROUNDED on purpose: it is the exact number
        # applied to `realised`, so `transferred()` reconciles to the cent and
        # a desk-wide reallocation sums to zero. Rounding it for looks made a
        # six-way split miss by 4e-6, which is small and is still a ledger that
        # does not balance.
        rec = {"ts": ts, "amount": float(amount), "reason": reason,
               "equity_after": round(self.equity(), 6)}
        self.transfers.append(rec)
        return rec

    def transferred(self) -> float:
        """Net cash given to (or taken from) this account since inception."""
        return sum(float(t["amount"]) for t in self.transfers)

    def accrue_interest(self, days: float = 1.0) -> float:
        """Credit the short rate on collateral that is not posted as margin.

        `days` is the gap since the last accrual, so a weekend or a missed tick
        does not quietly lose its interest.
        """
        if self.rf_annual <= 0:
            return 0.0
        idle = max(0.0, self.equity() - self.gross_exposure())
        earned = idle * self.rf_annual * (days / 365.0)
        self.realised += earned
        self.interest_earned += earned
        return earned

    def charge_funding(self, rates: dict[str, float], ts: str) -> float:
        """Funding on the notional held. Positive rate = longs pay shorts."""
        total = 0.0
        for sym, lot in self.positions.items():
            r = rates.get(sym)
            if r is None or not pd.notna(r):
                continue
            total += lot.qty * self.marks.get(sym, lot.entry) * r
        self.realised -= total
        self.funding_paid += total
        return total

    # ---- persistence ---------------------------------------------------
    def as_dict(self) -> dict:
        d = asdict(self)
        d["positions"] = {s: asdict(l) for s, l in self.positions.items()}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Account":
        """Tolerant of unknown keys, so a file written by a newer build still
        loads. `cls(**d)` would raise TypeError on one unexpected field and the
        live track record is the only genuinely out-of-sample evidence here --
        it must not be lost to a schema change."""
        pos = {s: Lot(**v) for s, v in (d.get("positions") or {}).items()}
        known = set(cls.__dataclass_fields__)
        kept = {k: v for k, v in d.items() if k in known}
        return cls(**{**kept, "positions": pos})

    def save(self, path: Path = STATE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.as_dict(), indent=1), encoding="utf-8")
        tmp.replace(path)     # atomic: a half-written account is not a recoverable state


def load(path: Path = STATE, initial: float = 10_000.0) -> Account:
    if not path.exists():
        return Account(initial=initial, realised=initial)
    return Account.from_dict(json.loads(path.read_text(encoding="utf-8")))
