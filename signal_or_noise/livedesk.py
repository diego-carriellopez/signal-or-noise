"""Six real agents, each with its own account, ticked one day at a time.

`desk.py` answers a question about supervision by running six return streams
through a walk-forward supervisor. The streams come from `portfolio.backtest`,
which computes a whole history at once. That is the right tool for the
question and the wrong thing to call an agent: nothing holds a position,
nothing is ticked, and there is no state to be wrong about.

This module gives each strategy a real `paper.Account` -- signed lots with
average entry prices, fills that cross the spread, settled realised P&L, a
persisted JSON state -- and advances them one day at a time. Run on a timer it
produces a forward record rather than a backtest, and the supervisor in
`desk.py` scores whatever actually happened.

Parity, which is the whole reason to trust it
---------------------------------------------
Two implementations of the same six strategies is two chances to be wrong.
`tests/test_livedesk.py` ticks the accounts day by day and asserts the equity
curves track `portfolio.backtest` closely. They agree because the cost models
are the same number reached two ways:

    backtest : turnover * (taker_fee 0.0005 + slippage 0.0002) = 7bp
    account  : fee 0.0005 on notional, and a fill at mark*(1 +/- 0.0002) = 7bp

Three deliberate differences, each a flag rather than a surprise:

* **Interest is off by default** (`rf_annual=0`). `paper.Account` credits the
  short rate on collateral beyond gross notional, and `portfolio.backtest`
  does not. Crediting it is more correct -- see the note in `paper.py`, which
  calls leaving it at zero a silent short position in cash. It is off here so
  the live desk reports the same numbers as the published backtest. Turning it
  on lifts every agent and breaks parity honestly.
* **Funding is off**, matching `desk.agent_returns`, which passes
  `apply_funding=False` because the cached panel has no funding series.
* **No no-trade band.** `agent.py` uses one because its signal has a 30-day
  horizon and the loop runs daily. Here a band would make the live curve
  diverge from the backtest for a reason that has nothing to do with the
  supervisor, so adjustments execute in full and only dust is skipped.

Running it forward
------------------
`run_live` backfills history; `tick_desk` is the daily step and `catch_up`
walks however many days the desk is behind, one at a time. Progress on a timer
needs two things the backfill does not:

* **State on disk** (`data/desk/desk_state.json`): who is still employed, each
  agent's peak, the day count, the review log. Without it every morning would
  re-employ the terminated agents.
* **A live tail** (`extend_with_live`): data.binance.vision publishes monthly,
  so the cached panel lags by up to a month and a desk reading only the
  archive never advances at all. The tail comes from `live.py`, and the
  overlap between the two sources is checked rather than assumed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import paper
from .desk import STRATEGIES, AgentSpec, Rules

__all__ = ["STATE_DIR", "agent_path", "load_agent", "signal_row", "tick_agent",
           "tick_all", "tick_desk", "backfill", "equity_frame", "LiveTick",
           "desk_state_path", "load_desk_state", "save_desk_state", "run_live",
           "extend_with_live", "catch_up", "SeamError"]

STATE_DIR = Path(__file__).resolve().parent.parent / "data" / "desk"
MAX_GROSS = 1.0
DUST = 1e-4            # fraction of equity below which a rebalance is skipped


@dataclass
class LiveTick:
    name: str
    asof: str
    equity: float
    gross: float
    n_positions: int
    fills: int
    traded_notional: float
    fees: float
    skipped: str = ""

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in
                ("name", "asof", "equity", "gross", "n_positions", "fills",
                 "traded_notional", "fees", "skipped")}


def agent_path(name: str, state_dir: Path | None = None) -> Path:
    return (state_dir or STATE_DIR) / f"{name}.json"


def load_agent(name: str, start_capital: float = 1_000.0,
               state_dir: Path | None = None,
               costs: tuple[float, float] | None = None) -> paper.Account:
    """Load or create one agent's account. Interest off -- see module docstring.

    `costs` is (taker_fee, slippage) and overrides the module defaults for
    this account only. It exists so the desk can be replayed at 20bp or 50bp
    instead of 7bp without touching global state: an allocator's first
    question about a crypto result is what it costs to trade it."""
    p = agent_path(name, state_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    acct = paper.load(p, initial=start_capital)
    acct.rf_annual = 0.0
    if costs is not None:
        acct.taker_fee, acct.slippage = float(costs[0]), float(costs[1])
    return acct


def signal_row(spec: AgentSpec, closes_upto: pd.DataFrame,
               max_gross: float = MAX_GROSS) -> pd.Series:
    """Today's target weights, from history ending today.

    The signals are causal -- rolling differences and rolling volatility -- so
    computing over the whole panel and slicing gives the same row as computing
    over history up to that date. The live path does the latter because that is
    what a running agent can actually see; `test_livedesk.py` asserts the two
    agree, which is the only reason the fast backfill path is allowed to exist.
    """
    sig = spec.make(closes_upto)
    w = sig.iloc[-1].astype(float)
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    gross = float(w.abs().sum())
    if gross > max_gross and gross > 0:
        w = w * (max_gross / gross)
    return w


def tick_agent(acct: paper.Account, spec: AgentSpec, closes_upto: pd.DataFrame,
               weights: pd.Series | None = None,
               max_gross: float = MAX_GROSS) -> LiveTick:
    """Advance one agent by one day.

    Order matters and mirrors the backtest's single lag. The account is marked
    to today's closes FIRST, which realises the P&L of the positions decided
    yesterday, and only then are today's weights computed and traded. Marking
    after trading would hand the agent a day of hindsight.
    """
    asof = str(pd.Timestamp(closes_upto.index[-1]).date())
    row = closes_upto.iloc[-1]
    marks = {s: float(p) for s, p in row.items()
             if np.isfinite(p) and p > 0}

    if acct.last_tick and asof <= acct.last_tick:
        return LiveTick(spec.name, asof, acct.equity(), 0.0,
                        len(acct.positions), 0, 0.0, 0.0,
                        skipped=f"already ticked through {acct.last_tick}")

    # 1. mark -- this is where yesterday's decisions pay off or do not
    for s, p in marks.items():
        acct.marks[s] = p

    equity = acct.equity()
    fees0, n0 = acct.fees_paid, len(acct.fills)
    if equity <= 0:
        acct.last_tick = asof
        return LiveTick(spec.name, asof, equity, 0.0, len(acct.positions), 0,
                        0.0, 0.0, skipped="account is wiped out")

    # 2. today's book
    w = signal_row(spec, closes_upto, max_gross) if weights is None else weights
    targets = {s: float(v) for s, v in w.items()
               if s in marks and abs(float(v)) > 0}

    # 3. close what is no longer wanted, then move the rest
    traded = 0.0
    for s in [x for x in list(acct.positions) if x not in targets]:
        # Exit at the LAST KNOWN mark, not the entry price. A symbol can lose
        # its price entirely -- 14 of them vanish from the cached panel on
        # 2022-02-26 and never return -- and closing those at entry silently
        # erases whatever unrealised P&L had accrued since. That single day cost
        # TREND 3.1% against the backtest and was the only disagreement in 425;
        # see tests/test_livedesk.py, which exists because of it.
        px = marks.get(s) or acct.marks.get(s) or acct.positions[s].entry
        f = acct.trade(s, -acct.positions[s].qty, px, asof, "exit-book")
        if f:
            traded += f["notional"]
    for s, wt in targets.items():
        px = marks[s]
        delta = (wt * equity) / px - acct.positions.get(s, paper.Lot()).qty
        if abs(delta * px) < max(equity * DUST, 0.01):
            continue
        f = acct.trade(s, delta, px, asof, "rebalance")
        if f:
            traded += f["notional"]

    acct.last_tick = asof
    acct.ticks += 1
    eq = acct.equity()
    acct.high_water = max(acct.high_water or 0.0, eq)
    acct.history.append({"d": asof, "e": round(eq, 4)})
    return LiveTick(spec.name, asof, eq, acct.gross_exposure() / eq if eq else 0.0,
                    len(acct.positions), len(acct.fills) - n0, traded,
                    acct.fees_paid - fees0)


def tick_all(closes_upto: pd.DataFrame, specs: list[AgentSpec] | None = None,
             rules: Rules | None = None, state_dir: Path | None = None,
             save: bool = True) -> list[LiveTick]:
    """One day, every agent, state persisted."""
    specs = specs or STRATEGIES
    rules = rules or Rules()
    out = []
    for spec in specs:
        acct = load_agent(spec.name, rules.start_capital, state_dir)
        t = tick_agent(acct, spec, closes_upto)
        if save and not t.skipped:
            acct.save(agent_path(spec.name, state_dir))
        out.append(t)
    return out


def backfill(closes: pd.DataFrame, specs: list[AgentSpec] | None = None,
             rules: Rules | None = None, state_dir: Path | None = None,
             start: str | None = None, warmup: int = 0,
             save: bool = True, progress=None) -> dict[str, paper.Account]:
    """Replay the whole history through the accounts, one day at a time.

    Signals are computed ONCE over the full panel rather than re-derived for
    every day. That is a shortcut, and it is only legitimate because the
    signals are causal; `test_livedesk.py` pins that the sliced row equals the
    incrementally computed one. Without that test this function would be a
    quiet lookahead bug.
    """
    specs = specs or STRATEGIES
    rules = rules or Rules()
    closes = closes.sort_index()
    sigs = {}
    for spec in specs:
        s = spec.make(closes).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        gross = s.abs().sum(axis=1)
        scale = (MAX_GROSS / gross).clip(upper=1.0).replace(
            [np.inf, -np.inf], 1.0).fillna(1.0)
        sigs[spec.name] = s.mul(scale, axis=0)

    accts = {s.name: load_agent(s.name, rules.start_capital, state_dir)
             for s in specs}
    idx = closes.index[warmup:]
    if start:
        idx = idx[idx >= pd.Timestamp(start, tz=idx.tz)]
    for i, ts in enumerate(idx):
        upto = closes.loc[:ts]
        for spec in specs:
            tick_agent(accts[spec.name], spec, upto,
                       weights=sigs[spec.name].loc[ts])
        if progress and i % 200 == 0:
            progress(i, len(idx), str(ts.date()))
    if save:
        for spec in specs:
            accts[spec.name].save(agent_path(spec.name, state_dir))
    return accts


def equity_frame(accts: dict[str, paper.Account]) -> pd.DataFrame:
    """Per-agent realised equity curve, from what the accounts actually did."""
    cols = {}
    for name, a in accts.items():
        if not a.history:
            continue
        s = pd.Series({pd.Timestamp(h["d"], tz="UTC"): float(h["e"])
                       for h in a.history})
        cols[name] = s.sort_index()
    return pd.DataFrame(cols).sort_index()


# --- the supervised live desk -----------------------------------------------

def run_live(closes: pd.DataFrame, specs: list[AgentSpec] | None = None,
             rules: Rules | None = None, state_dir: Path | None = None,
             warmup: int = 0, save: bool = True, progress=None,
             costs: tuple[float, float] | None = None):
    """Tick six real accounts forward, reviewing and firing as we go.

    The difference from `desk.run_desk` is that nothing is simulated. Each
    agent holds positions in its own `paper.Account`, the supervisor scores
    what those accounts actually did, and a fired agent stops being ticked --
    its last balance is simply what it has, which is the "remaining balance
    preserved" of the pitch, reached by actually not trading any more.
    """
    from . import desk as desk_mod

    specs = specs or STRATEGIES
    rules = rules or Rules()
    closes = closes.sort_index()

    sigs = {}
    for spec in specs:
        s = spec.make(closes).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        g = s.abs().sum(axis=1)
        sc = (MAX_GROSS / g).clip(upper=1.0).replace([np.inf, -np.inf], 1.0).fillna(1.0)
        sigs[spec.name] = s.mul(sc, axis=0)

    accts = {s.name: load_agent(s.name, rules.start_capital, state_dir, costs)
             for s in specs}
    live = {s.name: True for s in specs}
    status = {s.name: "PASS" for s in specs}
    peak = {s.name: rules.start_capital for s in specs}
    reviews: list[desk_mod.Review] = []
    idx = closes.index[warmup:]

    for i, ts in enumerate(idx):
        upto = closes.loc[:ts]
        for spec in specs:
            if live[spec.name]:
                tick_agent(accts[spec.name], spec, upto,
                           weights=sigs[spec.name].loc[ts])
                peak[spec.name] = max(peak[spec.name], accts[spec.name].equity())
        if progress and i % 200 == 0:
            progress(i, len(idx), str(ts.date()))

        if (i + 1) % rules.review_every or i < rules.review_every:
            continue

        cards, fired = [], []
        n_live = sum(live.values())
        for spec in specs:
            if not live[spec.name]:
                continue
            a = accts[spec.name]
            eq = pd.Series({pd.Timestamp(h["d"]): float(h["e"]) for h in a.history}
                           ).sort_index()
            r = eq.pct_change().dropna()
            c = desk_mod._score(spec.name, r, a.equity(), rules.start_capital,
                                max(n_live, 1), rules)
            c = desk_mod._decide(c, a.equity() / peak[spec.name] - 1.0, rules)
            if c.status in (desk_mod.FIRED_RISK, desk_mod.FIRED_PERF):
                live[spec.name] = False
                fired.append(spec.name)
            status[spec.name] = c.status
            cards.append(c)
        if not cards:
            continue
        _settle(fired, accts, live, peak, closes.loc[ts], str(ts.date()), rules)
        cards.sort(key=lambda x: x.sharpe, reverse=True)
        reviews.append(desk_mod.Review(
            date=str(ts.date()), day=i + 1, cards=cards, fired=fired,
            capital={k: accts[k].equity() for k in accts}))

    if save:
        for spec in specs:
            accts[spec.name].save(agent_path(spec.name, state_dir))
        # Hand the daily timer the supervisor's state as well as the accounts.
        # Without this the first --tick after a --backfill reads a fresh state,
        # finds everyone employed, and resurrects the five it just fired.
        save_desk_state({
            "days": len(idx),
            "last_date": str(idx[-1].date()) if len(idx) else "",
            "live": dict(live), "status": dict(status),
            "peak": {k: float(v) for k, v in peak.items()},
            "reviews": [{"date": r.date, "day": r.day, "fired": r.fired,
                         "cards": [c.as_dict() for c in r.cards]}
                        for r in reviews],
        }, state_dir)

    eq = equity_frame(accts).ffill()
    rets = eq.pct_change()
    final = {k: ("RUNNING" if live[k] else status[k]) for k in live}
    return desk_mod.DeskResult(rules=rules, reviews=reviews, equity=eq,
                               desk_equity=eq.sum(axis=1), final=final,
                               returns=rets), accts


# --- persistent desk state: who is still employed ---------------------------
#
# `tick_all` above ticks whatever it is given, which is correct for a backfill
# driven by `run_live` (that function holds `live` in a local). On a TIMER
# there is no enclosing loop to hold it, so without state on disk every
# morning's tick would resurrect the five terminated agents and trade them
# forever -- the leaderboard would say FIRED while the account kept filling.
# This is that missing state, and `tick_desk` is the supervised daily step.

DESK_STATE = "desk_state.json"


def desk_state_path(state_dir: Path | None = None) -> Path:
    return (state_dir or STATE_DIR) / DESK_STATE


def load_desk_state(specs: list[AgentSpec] | None = None,
                    rules: Rules | None = None,
                    state_dir: Path | None = None) -> dict:
    """Read the supervisor's own state, or a fresh one if there is none."""
    specs = specs or STRATEGIES
    rules = rules or Rules()
    p = desk_state_path(state_dir)
    if p.exists():
        st = json.loads(p.read_text())
    else:
        st = {}
    st.setdefault("days", 0)
    st.setdefault("last_date", "")
    st.setdefault("reviews", [])
    for key, default in (("live", True), ("status", "PASS"),
                         ("peak", rules.start_capital)):
        st.setdefault(key, {})
        for s in specs:
            st[key].setdefault(s.name, default)
    return st


def save_desk_state(st: dict, state_dir: Path | None = None) -> Path:
    p = desk_state_path(state_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(st, indent=1, sort_keys=True))
    return p


def tick_desk(closes_upto: pd.DataFrame, specs: list[AgentSpec] | None = None,
              rules: Rules | None = None, state_dir: Path | None = None,
              save: bool = True) -> tuple[list[LiveTick], object | None]:
    """One supervised day: tick the employed, then review if one is due.

    Returns the ticks and the `desk.Review` if this day was a review day.
    A terminated agent is not ticked at all -- its balance simply sits there,
    which is the "remaining balance preserved" of the pitch reached by
    actually not trading rather than by writing it on a slide.
    """
    from . import desk as desk_mod

    specs = specs or STRATEGIES
    rules = rules or Rules()
    st = load_desk_state(specs, rules, state_dir)

    ticks, accts = [], {}
    for spec in specs:
        acct = load_agent(spec.name, rules.start_capital, state_dir)
        accts[spec.name] = acct
        if not st["live"][spec.name]:
            ticks.append(LiveTick(name=spec.name, asof=acct.last_tick or "",
                                  equity=acct.equity(), gross=0.0,
                                  n_positions=len(acct.positions), fills=0,
                                  traded_notional=0.0, fees=0.0,
                                  skipped=f"terminated ({st['status'][spec.name]})"))
            continue
        t = tick_agent(acct, spec, closes_upto)
        if not t.skipped:
            st["peak"][spec.name] = max(st["peak"][spec.name], acct.equity())
            if save:
                acct.save(agent_path(spec.name, state_dir))
        ticks.append(t)

    advanced = [t for t in ticks if not t.skipped]
    if not advanced:
        return ticks, None            # stale panel: do not age the clock

    st["days"] += 1
    st["last_date"] = advanced[0].asof

    review = None
    # Same cadence as run_live: every `review_every` days, first one skipped so
    # the supervisor is never asked to judge three weeks of history.
    if st["days"] % rules.review_every == 0 and st["days"] > rules.review_every:
        n_live = sum(1 for s in specs if st["live"][s.name])
        cards, fired = [], []
        for spec in specs:
            if not st["live"][spec.name]:
                continue
            a = accts[spec.name]
            eq = pd.Series({pd.Timestamp(h["d"]): float(h["e"])
                            for h in a.history}).sort_index()
            r = eq.pct_change().dropna()
            c = desk_mod._score(spec.name, r, a.equity(), rules.start_capital,
                                max(n_live, 1), rules)
            c = desk_mod._decide(c, a.equity() / st["peak"][spec.name] - 1.0, rules)
            if c.status in (desk_mod.FIRED_RISK, desk_mod.FIRED_PERF):
                st["live"][spec.name] = False
                fired.append(spec.name)
            st["status"][spec.name] = c.status
            cards.append(c)
        if cards:
            _settle(fired, accts, st["live"], st["peak"],
                    closes_upto.iloc[-1], st["last_date"], rules)
            if save:
                for k in fired:
                    accts[k].save(agent_path(k, state_dir))
                for k, v in st["live"].items():
                    if v:
                        accts[k].save(agent_path(k, state_dir))
            cards.sort(key=lambda x: x.sharpe, reverse=True)
            review = desk_mod.Review(date=st["last_date"], day=st["days"],
                                     cards=cards, fired=fired,
                                     capital={k: a.equity()
                                              for k, a in accts.items()})
            st["reviews"].append({"date": review.date, "day": review.day,
                                  "fired": fired,
                                  "cards": [c.as_dict() for c in cards]})

    if save:
        save_desk_state(st, state_dir)
    return ticks, review


# --- closing the gap between the archive and today --------------------------
#
# data.binance.vision publishes MONTHLY, so the cached panel lags by up to a
# month: on 2026-12-18 it ended 2026-11-30. A desk on a daily timer that reads
# only the cached panel therefore exits "already ticked" every single day and
# never advances -- the mechanism is live and the record is frozen.
#
# `live.py` already solves this for the console: the archive with a REST tail
# from fapi.binance.com joined onto the end, partial bars dropped. These two
# functions put the desk on that same footing, with the one extra thing a
# supervised desk needs and a dashboard does not -- the missing days are
# replayed ONE AT A TIME, so reviews land on the days they would have landed on
# and a seventeen-day gap cannot be crossed in a single tick.

class SeamError(RuntimeError):
    """The cached panel and the live tail cannot be joined without inventing bars."""


def extend_with_live(cached: pd.DataFrame, now: pd.Timestamp | None = None,
                     lookback_days: int = 400,
                     tol: float = 1e-6) -> tuple[pd.DataFrame, dict]:
    """Cached close panel with a live REST tail, or a raised error.

    The overlap between the two sources is the check that they agree. A *gap*
    would mean silently missing bars, so it raises rather than interpolating --
    the same contract `live.stitch` applies per symbol, applied to the panel.
    """
    from . import live

    cached = cached.sort_index()
    tail = live.panel(list(cached.columns), "1d", lookback_days, now=now)
    if tail.empty:
        raise SeamError("live.panel returned nothing -- no network, or every "
                        "symbol failed")

    tail = tail.reindex(columns=cached.columns)
    last = cached.index[-1]
    if tail.index[0] > last:
        raise SeamError(
            f"gap between the archive (ends {last.date()}) and the live tail "
            f"(starts {tail.index[0].date()}): {(tail.index[0] - last).days} "
            "days would be missing. Rebuild the panel with "
            "scripts/build_panel.py, or raise lookback_days.")

    both = cached.index.intersection(tail.index)
    diff = 0.0
    if len(both):
        a, b = cached.loc[both], tail.loc[both]
        d = (a - b).abs() / a.abs().replace(0.0, np.nan)
        diff = float(np.nanmax(d.to_numpy())) if d.notna().any().any() else 0.0

    fresh = tail.loc[tail.index > last]
    out = pd.concat([cached, fresh]).sort_index()
    info = {"cached_end": str(last.date()),
            "tail_start": str(tail.index[0].date()),
            "tail_end": str(tail.index[-1].date()),
            "overlap_days": int(len(both)),
            "max_rel_diff": diff,
            "added_days": int(len(fresh)),
            "disagrees": bool(diff > tol)}
    return out, info


def catch_up(closes: pd.DataFrame, specs: list[AgentSpec] | None = None,
             rules: Rules | None = None, state_dir: Path | None = None,
             save: bool = True, max_days: int = 400,
             progress=None) -> tuple[list[list[LiveTick]], list]:
    """Advance the desk one supervised day at a time up to the panel's end.

    Replaying the missing days individually rather than jumping to the last
    one is the whole point: `tick_desk` counts days to decide when a review is
    due, and a review that should have fired an agent three weeks ago must
    still fire it, on that day's numbers.
    """
    specs = specs or STRATEGIES
    rules = rules or Rules()
    closes = closes.sort_index()

    st = load_desk_state(specs, rules, state_dir)
    last = st["last_date"]
    pending = closes.index if not last else closes.index[
        closes.index > pd.Timestamp(last, tz=closes.index.tz)]
    if len(pending) > max_days:
        raise SeamError(
            f"{len(pending)} days to catch up, over the {max_days} limit. "
            "That is a backfill, not a tick -- run --backfill instead.")

    all_ticks, reviews = [], []
    for i, ts in enumerate(pending):
        ticks, review = tick_desk(closes.loc[:ts], specs, rules, state_dir, save)
        all_ticks.append(ticks)
        if review is not None:
            reviews.append(review)
        if progress:
            progress(i + 1, len(pending), str(ts.date()))
    return all_ticks, reviews


# --- termination and reallocation on real accounts --------------------------
#
# Two things the vectorised desk can paper over and a real account cannot.
#
# 1. "Trading access revoked" has to mean something. Until now a terminated
#    agent simply stopped being ticked, so its 45 open perpetual positions sat
#    frozen forever and its reported balance included unrealised P&L that was
#    never settled. A preserved balance that was never realised is a fiction,
#    and flattening it costs real money -- about 7bp of gross notional.
#
# 2. Moving a fired agent's money to the survivors requires CASH, which only
#    exists once the book is flat. See FINDINGS 19 for why doing this naively
#    is worse than not doing it at all.

def _settle(fired: list[str], accts: dict[str, paper.Account],
            live: dict[str, bool], peak: dict, row, ts: str, rules) -> None:
    """What happens to an agent the moment it is terminated."""
    if not fired:
        return
    marks = {s: float(v) for s, v in row.items()
             if v is not None and np.isfinite(v) and v > 0}
    if rules.flatten_on_termination:
        for k in fired:
            flatten_agent(accts[k], marks, ts)
    if rules.reallocate:
        reallocate_from(fired, accts, live, peak, ts,
                        scale_peak=rules.scale_peak_on_deposit)


def flatten_agent(acct: paper.Account, marks: dict[str, float], ts: str,
                  reason: str = "terminated") -> float:
    """Close every position at the given marks. Returns the cost in equity."""
    before = acct.equity(marks)
    for sym in list(acct.positions):
        lot = acct.positions[sym]
        px = marks.get(sym) or acct.marks.get(sym) or lot.entry
        if px and px > 0:
            acct.trade(sym, -lot.qty, float(px), ts, reason)
    return acct.equity(marks) - before


def reallocate_from(fired: list[str], accts: dict[str, paper.Account],
                    live: dict[str, bool], peak: dict[str, float], ts: str,
                    scale_peak: bool = True) -> list[dict]:
    """Split the terminated agents' cash equally among the survivors.

    `scale_peak` is the whole finding. A deposit raises the balance, and if the
    high-water mark is left alone it simply re-pegs to the new, larger balance
    -- which RESETS the survivor's drawdown to zero and hands it a fresh risk
    budget. Scaling the peak by the same factor keeps the drawdown percentage
    untouched, which is what a drawdown limit is supposed to mean.
    """
    survivors = [k for k, v in live.items() if v]
    if not fired or not survivors:
        return []
    freed = sum(accts[k].equity() for k in fired)
    if freed <= 0:
        return []
    moves = []
    for k in fired:
        moves.append(accts[k].transfer(-accts[k].equity(), ts, "reallocated out"))
        _mark_history(accts[k], ts)
    share = freed / len(survivors)
    for k in survivors:
        before = accts[k].equity()
        moves.append(accts[k].transfer(share, ts, "reallocated in"))
        _mark_history(accts[k], ts)
        if scale_peak and before > 0:
            peak[k] *= accts[k].equity() / before
    return moves


def _mark_history(acct: paper.Account, ts: str) -> None:
    """Record the post-transfer balance on the equity curve.

    Without this a drained account's curve simply stops at its last traded day,
    and `equity_frame` forward-fills that stale value forever -- so the desk
    total counts the same money twice, once in the account it left and once in
    the account it went to. That is how slide 9 came to claim +133% for a run
    that actually lost money.
    """
    e = float(acct.equity())
    if acct.history and acct.history[-1]["d"] == ts:
        acct.history[-1]["e"] = e
    else:
        acct.history.append({"d": ts, "e": e})
