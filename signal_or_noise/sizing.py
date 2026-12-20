"""Size a trade you already want to make, using only what survived testing.

The systematic book answers "what should I hold?". This answers the other
question: you have a thesis, how large should the position be and what is it
going to cost you?

Every check here is a finding from the audit turned into a live guard:

  volatility targeting   halved maximum drawdown in testing, and is a
                         deterministic function of observable volatility -- no
                         statistical faith required. It sets the size.

  funding                averages 8.69%/yr and is charged three times a day. The
                         course that prompted this project never lists it even as
                         a cost; here it is quoted against your risk budget, so a
                         long hold that eats its own stop distance is visible
                         before you take it.

  liquidation distance   on the course's own worked example, 20x liquidates at
                         60,125 while the stop sits at 59,500 -- the position dies
                         before the "bounded worst case" is reached. That is now
                         a hard flag rather than a footnote.

  regime                 a mean-reversion or grid thesis needs VR < 1. BTC at
                         1H-4H measured 0.94-1.00 with every |z| < 2. If you
                         declare that kind of thesis and the market is a random
                         walk, you get told.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field

import numpy as np
import pandas as pd

from . import grid, live, regime, signals

LONG, SHORT = 1, -1

# Theses that require mean reversion to make money. Naming them lets the tool
# check the premise instead of just the arithmetic.
REVERSION_THESES = {"mean_reversion", "grid", "range", "fade", "elliott"}
TREND_THESES = {"momentum", "trend", "breakout"}


@dataclass
class Flag:
    level: str      # "block" | "warn" | "info"
    message: str


@dataclass
class SizedTrade:
    symbol: str
    direction: int
    entry: float
    stop: float
    leverage: float
    hold_days: int

    realised_vol: float
    risk_amount: float          # dollars at risk to the stop
    risk_pct: float
    stop_distance_pct: float

    size_by_risk: float         # notional implied by the stop
    size_by_vol_target: float   # notional implied by volatility targeting
    notional: float             # the binding constraint -- the smaller of the two
    binding: str
    quantity: float
    margin: float

    funding_daily: float
    funding_cost: float         # over the intended hold
    funding_pct_of_risk: float

    liquidation: float | None
    liquidation_inside_stop: bool

    regime_verdict: str
    thesis: str
    flags: list[Flag] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["flags"] = [asdict(f) for f in self.flags]
        return d


def size_trade(
    symbol: str,
    direction: int,
    entry: float,
    stop: float,
    equity: float = 10_000.0,
    risk_pct: float = 0.01,
    leverage: float = 1.0,
    hold_days: int = 30,
    thesis: str = "momentum",
    target_vol: float = 0.20,
    bars: pd.DataFrame | None = None,
    funding_daily: float | None = None,
    use_live: bool = True,
) -> SizedTrade:
    """Size one position and report everything that will eat it.

    Two independent sizes are computed and the **smaller** binds. The stop-based
    size caps the loss if the thesis is simply wrong; the volatility-based size
    caps how much the position moves the portfolio day to day. A trade with a
    tight stop on a violent asset passes the first and fails the second, and it
    is the second that produced the drawdown reduction in testing.
    """
    flags: list[Flag] = []

    if direction not in (LONG, SHORT):
        raise ValueError("direction must be +1 (long) or -1 (short)")
    if entry <= 0:
        raise ValueError("entry must be positive")
    if direction == LONG and stop >= entry:
        raise ValueError("a long's stop must sit below the entry")
    if direction == SHORT and stop <= entry:
        raise ValueError("a short's stop must sit above the entry")

    # --- market state --------------------------------------------------------
    if bars is None and use_live:
        bars = live.series(symbol, "1d", 400)
    vol = float("nan")
    if bars is not None and len(bars) > 35:
        r = bars["close"].pct_change(fill_method=None)
        vol = float(signals.realised_vol(r.to_frame("x"), 30).iloc[-1, 0])

    if funding_daily is None:
        funding_daily = 0.0
        if use_live:
            f = live.current_funding()
            if not f.empty and symbol in f.index:
                funding_daily = float(f.loc[symbol, "funding_daily"])

    # --- the two sizes -------------------------------------------------------
    stop_dist = abs(entry - stop) / entry
    risk_amount = equity * risk_pct
    size_by_risk = risk_amount / stop_dist if stop_dist > 0 else 0.0

    if np.isfinite(vol) and vol > 0:
        size_by_vol = equity * (target_vol / vol)
    else:
        size_by_vol = size_by_risk
        flags.append(Flag("warn", "No volatility estimate available; sizing on the stop alone."))

    notional = min(size_by_risk, size_by_vol)
    binding = "stop" if size_by_risk <= size_by_vol else "volatility target"
    quantity = notional / entry
    margin = notional / max(leverage, 1e-9)

    # --- funding -------------------------------------------------------------
    # A long pays positive funding; a short receives it. Same convention as
    # portfolio.backtest, and pinned by a test in both paths.
    funding_cost = notional * funding_daily * hold_days * (1 if direction == LONG else -1)
    funding_pct_of_risk = funding_cost / risk_amount if risk_amount else 0.0

    if funding_cost > 0 and funding_pct_of_risk > 0.25:
        flags.append(Flag(
            "warn",
            f"Funding costs ${funding_cost:,.0f} over {hold_days} days -- "
            f"{funding_pct_of_risk:.0%} of your risk budget before the trade moves."
        ))
    elif funding_cost < 0:
        flags.append(Flag(
            "info",
            f"This position receives ${abs(funding_cost):,.0f} of funding over {hold_days} days."
        ))

    # --- liquidation ---------------------------------------------------------
    liq = None
    liq_inside = False
    if leverage > 1:
        liq = grid.liquidation_price(entry, leverage)
        if direction == SHORT:
            liq = entry * (1 + 1.0 / leverage - 0.005)
        liq_inside = (liq > stop) if direction == LONG else (liq < stop)
        if liq_inside:
            flags.append(Flag(
                "block",
                f"At {leverage:g}x, liquidation ({liq:,.2f}) sits inside your stop "
                f"({stop:,.2f}). The position dies before the stop protects it -- "
                f"reduce leverage to at most {_max_safe_leverage(entry, stop, direction):.1f}x."
            ))

    # --- regime --------------------------------------------------------------
    verdict = "unknown"
    if bars is not None and len(bars) > 300:
        rr = np.diff(np.log(bars["close"].to_numpy()))
        prof = regime.vr_profile(rr)
        trend = int((prof.regime == "trend").sum())
        revert = int((prof.regime == "revert").sum())
        verdict = ("trending" if trend > revert and trend else
                   "mean-reverting" if revert else "random walk")

    t = thesis.lower().strip()
    if t in REVERSION_THESES and verdict in ("random walk", "trending"):
        flags.append(Flag(
            "warn",
            f"A {thesis} thesis needs mean reversion, but the variance ratio reads "
            f"'{verdict}'. This is the premise that failed testing -- the grid strategy "
            f"hit its take-profit in 0 of 223 deployments."
        ))
    if t in TREND_THESES and verdict == "mean-reverting":
        flags.append(Flag("warn",
                          "A trend thesis in a mean-reverting regime; consider a shorter horizon."))
    if t == "elliott":
        flags.append(Flag(
            "warn",
            "Fibonacci retracement levels fit worse than random data in testing "
            "(31 of 36 configurations, z up to +6.9). Levels drawn this way carry no "
            "measured edge."
        ))

    if np.isfinite(vol) and vol > 1.5:
        flags.append(Flag("info", f"Realised volatility is {vol:.0%} annualised; size is small by design."))

    return SizedTrade(
        symbol=symbol, direction=direction, entry=entry, stop=stop,
        leverage=leverage, hold_days=hold_days,
        realised_vol=vol, risk_amount=risk_amount, risk_pct=risk_pct,
        stop_distance_pct=stop_dist,
        size_by_risk=size_by_risk, size_by_vol_target=size_by_vol,
        notional=notional, binding=binding, quantity=quantity, margin=margin,
        funding_daily=funding_daily, funding_cost=funding_cost,
        funding_pct_of_risk=funding_pct_of_risk,
        liquidation=liq, liquidation_inside_stop=liq_inside,
        regime_verdict=verdict, thesis=thesis, flags=flags,
    )


def _max_safe_leverage(entry: float, stop: float, direction: int,
                       maintenance: float = 0.005) -> float:
    """Highest leverage that still leaves liquidation beyond the stop."""
    dist = abs(entry - stop) / entry
    denom = dist + maintenance
    return float(max(1.0, 1.0 / denom)) if denom > 0 else 1.0
