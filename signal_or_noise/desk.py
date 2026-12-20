"""A trading desk that fires its own agents -- and says when it cannot.

Six strategy agents, equal capital, the same market, one supervisor. The
supervisor scores every agent on the four numbers a desk actually uses -- net
P&L, win rate, max drawdown, risk-adjusted return -- ranks them, and fires the
ones that fail. The fired agent's strategy is disabled, its trading access is
revoked, and its remaining balance is preserved.

What makes this one different from every other version of this idea:

    An agent that is down after six weeks is not necessarily a bad agent.
    It is usually an agent you cannot yet distinguish from a bad agent.

So firing is split into two rules that are NOT the same kind of decision:

  * FIRED_RISK -- the agent breached its drawdown limit. This needs no
    statistics at all. It is a risk decision, it is immediate, and it is
    correct even if the agent is secretly brilliant. You stop the bleeding
    and argue later.

  * FIRED_PERFORMANCE -- the agent is genuinely worse than luck would
    explain. This is an INFERENCE, and it requires enough observations to
    support it. `signal_or_noise.verify.minimum_detectable_sharpe` says how many,
    pricing in the fact that we are reviewing several agents at once and
    firing the worst, which is exactly the selection problem the rest of
    this repo is about.

Everything in between -- negative, ugly, and unresolvable -- is REVIEW, and
the desk says so rather than pretending to a verdict. Section 15 of FINDINGS
is what happens when you let a plausible number stand in for a resolved one.

The rules are fixed in `Rules` before the desk runs, as a pre-registration.
Tuning them after seeing the leaderboard would make the whole thing a backtest
of the supervisor, which is the failure this project exists to document.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Callable

import numpy as np
import pandas as pd

from . import portfolio, signals
from .verify import minimum_detectable_sharpe

__all__ = ["Rules", "AgentSpec", "Scorecard", "Review", "DeskResult",
           "STRATEGIES", "build_signals", "agent_returns", "run_desk"]

ANNUAL = 365.0

PASS, REVIEW, FIRED_RISK, FIRED_PERF = (
    "PASS", "REVIEW", "FIRED_RISK", "FIRED_PERFORMANCE")


@dataclass(frozen=True)
class Rules:
    """Fixed before the desk runs. Changing these after looking is cheating."""

    start_capital: float = 1_000.0
    # 1.75x the 20% annualised volatility these strategies target. Chosen as a
    # prior from the vol target, not tuned to the leaderboard -- and the CLI
    # prints the sensitivity across -25% to no limit at all, because a single
    # threshold that happens to flatter the story is how this goes wrong.
    dd_limit: float = -0.35        # fire for risk below this, from own peak
    review_every: int = 21         # trading days between reviews
    min_days: int = 60             # no performance firing before this
    power: float = 0.80
    alpha: float = 0.05
    reallocate: bool = False       # post says "remaining balance preserved"
    # When capital is moved to a survivor, its high-water mark moves with it,
    # so the drawdown PERCENTAGE is untouched -- which is what a drawdown limit
    # is supposed to mean. Setting this False reproduces the first
    # implementation, where the peak did not move: the deposit re-pegged it on
    # the next bar, which RESET the agent's drawdown to zero and handed it a
    # fresh -35% of runway. That kept losing agents alive for years. It is kept
    # only to reproduce the finding. See FINDINGS 19.
    scale_peak_on_deposit: bool = True
    # Does "trading access revoked" close the book, or just stop touching it?
    # Only the live path can answer: the vectorised desk has no positions to
    # close. Closing settles the unrealised P&L a frozen book reports but never
    # earned, and costs about 7bp of gross notional to do. See FINDINGS 19.
    flatten_on_termination: bool = True


@dataclass(frozen=True)
class AgentSpec:
    name: str
    kind: str
    make: Callable[[pd.DataFrame], pd.DataFrame]
    blurb: str = ""


# Six agents, each built from a signal already in this repo and already
# tested. The names are the ones a desk would use; the mechanics are
# `signal_or_noise.signals`, unchanged.
STRATEGIES: list[AgentSpec] = [
    AgentSpec("TREND", "trend",
              lambda c: signals.tsmom(c, lookback=30, scale="vol"),
              "30-day time-series momentum, volatility scaled"),
    AgentSpec("BREAKOUT", "cross-sectional",
              lambda c: signals.xsmom(c, lookback=30),
              "long the top 30% of 30-day returns, short the bottom"),
    AgentSpec("REVERSAL", "contrarian",
              lambda c: -signals.xsmom(c, lookback=5),
              "5-day cross-sectional reversal: buys the recent losers"),
    AgentSpec("SCALPING", "high-turnover",
              lambda c: signals.tsmom(c, lookback=3, scale="vol"),
              "3-day momentum. Trades constantly; pays for the privilege"),
    AgentSpec("MACRO", "slow trend",
              lambda c: signals.tsmom(c, lookback=90, scale="vol"),
              "90-day momentum. Patient, and rarely has anything to say"),
    AgentSpec("PASSIVE", "benchmark",
              lambda c: signals.vol_targeted_bh(c),
              "volatility-targeted buy and hold -- the bar, not a strategy"),
]


@dataclass
class Scorecard:
    """What the supervisor sees for one agent at one review."""

    name: str
    days: int
    equity: float
    pnl_pct: float
    win_rate: float
    max_dd: float          # worst drawdown over the agent's whole live history
    dd_now: float          # drawdown from peak AT THIS REVIEW -- what the rule sees
    sharpe: float
    floor: float            # smallest Sharpe resolvable on this much history
    resolvable: bool        # |sharpe| >= floor
    status: str
    reason: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Review:
    date: str
    day: int
    cards: list[Scorecard]
    fired: list[str] = field(default_factory=list)
    # Capital per agent immediately AFTER this review's reallocation, so the
    # path of freed money is inspectable rather than inferred.
    capital: dict = field(default_factory=dict)


@dataclass
class DeskResult:
    rules: Rules
    reviews: list[Review]
    equity: pd.DataFrame          # per-agent equity, daily
    desk_equity: pd.Series
    final: dict[str, str]         # name -> terminal status
    returns: pd.DataFrame

    def summary(self) -> dict:
        fired_risk = [n for n, s in self.final.items() if s == FIRED_RISK]
        fired_perf = [n for n, s in self.final.items() if s == FIRED_PERF]
        n_cards = sum(len(r.cards) for r in self.reviews)
        unresolvable = sum(1 for r in self.reviews for c in r.cards
                           if c.sharpe < 0 and not c.resolvable)
        return {
            "reviews": len(self.reviews),
            "scorecards": n_cards,
            "fired_for_risk": fired_risk,
            "fired_for_performance": fired_perf,
            "still_running": [n for n, s in self.final.items()
                              if s not in (FIRED_RISK, FIRED_PERF)],
            "negative_but_unresolvable": unresolvable,
            "share_unresolvable": unresolvable / n_cards if n_cards else float("nan"),
            "desk_return": float(self.desk_equity.iloc[-1] /
                                 self.desk_equity.iloc[0] - 1.0),
        }


def build_signals(closes: pd.DataFrame,
                  specs: list[AgentSpec] | None = None) -> dict[str, pd.DataFrame]:
    specs = specs or STRATEGIES
    return {s.name: s.make(closes) for s in specs}


def agent_returns(closes: pd.DataFrame, specs: list[AgentSpec] | None = None,
                  costs: portfolio.Costs | None = None) -> pd.DataFrame:
    """Daily net return series per agent, costs charged, one lag, same market."""
    costs = costs or portfolio.Costs(apply_funding=False)
    out = {}
    for name, sig in build_signals(closes, specs).items():
        out[name] = portfolio.backtest(sig, closes, costs=costs).returns
    return pd.DataFrame(out).sort_index()


def _score(name: str, r: pd.Series, equity: float, start: float,
           n_agents: int, rules: Rules) -> Scorecard:
    r = r.dropna()
    days = int(r.size)
    eq = (1.0 + r).cumprod()
    max_dd = float((eq / eq.cummax() - 1.0).min()) if days else 0.0
    sd = float(r.std())
    sharpe = float(r.mean() / sd * np.sqrt(ANNUAL)) if sd > 0 else 0.0
    floor = minimum_detectable_sharpe(
        max(days, 3) / ANNUAL, n_trials=n_agents, periods_per_year=ANNUAL,
        power=rules.power, alpha=rules.alpha)
    floor = float(floor) if np.isfinite(floor) else float("inf")
    return Scorecard(
        name=name, days=days, equity=float(equity),
        pnl_pct=float(equity / start - 1.0),
        win_rate=float((r > 0).mean()) if days else float("nan"),
        max_dd=max_dd, dd_now=float("nan"), sharpe=sharpe, floor=floor,
        resolvable=bool(abs(sharpe) >= floor), status=PASS,
    )


def _decide(c: Scorecard, dd_from_peak: float, rules: Rules) -> Scorecard:
    """The pre-registered rule. Risk first -- it needs no inference."""
    c.dd_now = float(dd_from_peak)
    if dd_from_peak <= rules.dd_limit:
        c.status = FIRED_RISK
        c.reason = (f"drawdown {dd_from_peak:.1%} breached the {rules.dd_limit:.0%} "
                    f"limit. A risk decision, not a judgement about skill")
        return c
    if c.sharpe >= 0:
        c.status = PASS
        c.reason = ""
        return c
    if c.days < rules.min_days:
        c.status = REVIEW
        c.reason = (f"negative, but only {c.days} days live -- below the "
                    f"{rules.min_days}-day minimum before a performance call")
        return c
    if c.resolvable:
        c.status = FIRED_PERF
        c.reason = (f"Sharpe {c.sharpe:.2f} is past the {c.floor:.2f} this much "
                    f"history can resolve. Genuinely worse than luck")
        return c
    c.status = REVIEW
    c.reason = (f"Sharpe {c.sharpe:.2f} but this record can only resolve "
                f"{c.floor:.2f}. Underperforming and UNRESOLVABLE -- firing "
                f"here would be firing on noise")
    return c


def run_desk(closes: pd.DataFrame, specs: list[AgentSpec] | None = None,
             rules: Rules | None = None,
             costs: portfolio.Costs | None = None) -> DeskResult:
    """Walk the desk forward, reviewing and firing by the rules above."""
    specs = specs or STRATEGIES
    rules = rules or Rules()
    rets = agent_returns(closes, specs, costs)
    rets = rets.dropna(how="all")
    names = list(rets.columns)
    n = len(names)

    cap = {k: rules.start_capital for k in names}
    peak = {k: rules.start_capital for k in names}
    live = {k: True for k in names}
    hired_at = {k: 0 for k in names}
    status = {k: PASS for k in names}

    eq_rows, reviews = [], []
    idx = rets.index

    for i, ts in enumerate(idx):
        for k in names:
            if live[k]:
                r = rets.at[ts, k]
                if np.isfinite(r):
                    cap[k] *= (1.0 + float(r))
                peak[k] = max(peak[k], cap[k])
        eq_rows.append(dict(cap))

        due = (i + 1) % rules.review_every == 0 and i >= rules.review_every
        if not due:
            continue

        cards, fired = [], []
        n_live = sum(live.values())
        for k in names:
            if not live[k]:
                continue
            hist = rets[k].iloc[hired_at[k]:i + 1]
            c = _score(k, hist, cap[k], rules.start_capital,
                       max(n_live, 1), rules)
            c = _decide(c, cap[k] / peak[k] - 1.0, rules)
            if c.status in (FIRED_RISK, FIRED_PERF):
                live[k] = False
                fired.append(k)
            status[k] = c.status
            cards.append(c)
        if not cards:
            continue          # everyone is already fired; nothing to sit for
        cards.sort(key=lambda x: x.sharpe, reverse=True)
        reviews.append(Review(date=str(ts.date()), day=i + 1,
                              cards=cards, fired=fired))
        if rules.reallocate and fired:
            freed = sum(cap[k] for k in fired)
            survivors = [k for k in names if live[k]]
            if survivors:
                for k in fired:
                    cap[k] = 0.0
                share = freed / len(survivors)
                for k in survivors:
                    before = cap[k]
                    cap[k] += share
                    if rules.scale_peak_on_deposit and before > 0:
                        # A deposit is not a gain: keep cap/peak unchanged.
                        peak[k] *= cap[k] / before
        reviews[-1].capital = dict(cap)

    eq = pd.DataFrame(eq_rows, index=idx)
    # Terminal status: an agent never fired is still running, whatever its last
    # review said.
    final = {k: ("RUNNING" if live[k] else status[k]) for k in names}
    return DeskResult(rules=rules, reviews=reviews, equity=eq,
                      desk_equity=eq.sum(axis=1), final=final, returns=rets)
