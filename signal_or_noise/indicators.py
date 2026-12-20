"""The indicators a "Citadel-grade technical analysis" prompt asks for.

This module exists to test a claim that circulates widely: that an LLM given a
list of technical indicators and told to act as a senior quant will produce a
tradeable edge. The list implemented here is not invented. It is transcribed
from one such prompt, which asks for, verbatim:

    trend direction on daily, weekly and monthly charts; key support and
    resistance levels; 50, 100 and 200-day moving average signals; RSI, MACD
    and Bollinger Bands; volume trends; chart patterns; Fibonacci levels;
    ideal entry, stop-loss and profit target; risk-to-reward ratio; a
    confidence rating from strong sell to strong buy

Every one of those is a decision with free parameters, and the point of the
exercise is that **the list is a multiple-testing machine.** A model asked to
pick the combination that looks best has searched a space nobody counted, and
the detection floor rises with the size of that space whether or not anyone
reports it. `signal_or_noise.verify` prices exactly that.

So the implementations below are deliberately the textbook ones with the
textbook parameters -- RSI 14, MACD 12/26/9, Bollinger 20 and 2 sigma, moving
averages 50/100/200. Nothing here is tuned, because tuning is the thing being
measured rather than the thing being done.

Each returns a DataFrame of target weights on the same index and columns as
`closes`, in the convention `signal_or_noise.portfolio.backtest` expects: a weight is
acted on the bar AFTER it is computed, and the caller applies the lag.
"""
from __future__ import annotations

import pandas as pd


def _ema(x: pd.DataFrame, span: int) -> pd.DataFrame:
    return x.ewm(span=span, adjust=False, min_periods=span).mean()


# --- the indicators ---------------------------------------------------------

def rsi(closes: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """Wilder's relative strength index, 0 to 100."""
    d = closes.diff()
    up = d.clip(lower=0.0)
    down = (-d).clip(lower=0.0)
    # Wilder's smoothing is an EMA with alpha = 1/window.
    au = up.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    ad = down.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = au / ad.where(ad > 0)
    out = 100.0 - 100.0 / (1.0 + rs)
    # A window with no down moves has an undefined ratio and a defined limit:
    # RSI is 100 there, not NaN. Dividing by a NaN instead would silently drop
    # every bar of a sustained one-directional run from the backtest -- which
    # is a meaningful share of a trending series, and exactly the bars a trend
    # rule is supposed to be acting on.
    out = out.mask((ad <= 0) & (au > 0), 100.0)
    out = out.mask((ad <= 0) & (au <= 0), 50.0)      # flat: neither side wins
    return out.where(au.notna() & ad.notna())


def macd(closes: pd.DataFrame, fast: int = 12, slow: int = 26,
         signal: int = 9) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The MACD line and its signal line."""
    line = _ema(closes, fast) - _ema(closes, slow)
    return line, _ema(line, signal)


def bollinger(closes: pd.DataFrame, window: int = 20,
              k: float = 2.0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Middle band, upper, lower."""
    mid = closes.rolling(window, min_periods=window).mean()
    sd = closes.rolling(window, min_periods=window).std()
    return mid, mid + k * sd, mid - k * sd


# --- the rules a prompt would produce from them -----------------------------

def ma_cross(closes: pd.DataFrame, fast: int = 50, slow: int = 200,
             long_only: bool = False) -> pd.DataFrame:
    """Long above the slow average, short below. The golden/death cross."""
    f = closes.rolling(fast, min_periods=fast).mean()
    s = closes.rolling(slow, min_periods=slow).mean()
    sig = (f > s).astype(float) - (0.0 if long_only else (f < s).astype(float))
    return sig.where(f.notna() & s.notna())


def rsi_reversion(closes: pd.DataFrame, window: int = 14, low: float = 30.0,
                  high: float = 70.0) -> pd.DataFrame:
    """Buy oversold, sell overbought -- the textbook reading of RSI."""
    r = rsi(closes, window)
    return ((r < low).astype(float) - (r > high).astype(float)).where(r.notna())


def rsi_trend(closes: pd.DataFrame, window: int = 14, low: float = 30.0,
              high: float = 70.0) -> pd.DataFrame:
    """The opposite reading: strength begets strength.

    Both readings are defensible in print and they are exact opposites, which
    is itself worth measuring: a framework that can justify either direction
    has not constrained anything.
    """
    return -rsi_reversion(closes, window, low, high)


def macd_cross(closes: pd.DataFrame, fast: int = 12, slow: int = 26,
               signal: int = 9) -> pd.DataFrame:
    """Long while the MACD line is above its signal line."""
    line, sig = macd(closes, fast, slow, signal)
    out = (line > sig).astype(float) - (line < sig).astype(float)
    return out.where(line.notna() & sig.notna())


def bollinger_reversion(closes: pd.DataFrame, window: int = 20,
                        k: float = 2.0) -> pd.DataFrame:
    """Buy the lower band, sell the upper one."""
    mid, up, lo = bollinger(closes, window, k)
    out = (closes < lo).astype(float) - (closes > up).astype(float)
    return out.where(mid.notna())


def bollinger_breakout(closes: pd.DataFrame, window: int = 20,
                       k: float = 2.0) -> pd.DataFrame:
    """The opposite reading again: a band break is a breakout, not a fade."""
    return -bollinger_reversion(closes, window, k)


def donchian_breakout(closes: pd.DataFrame, window: int = 55) -> pd.DataFrame:
    """Support and resistance, made mechanical: the N-day high and low."""
    hi = closes.rolling(window, min_periods=window).max()
    lo = closes.rolling(window, min_periods=window).min()
    out = (closes >= hi).astype(float) - (closes <= lo).astype(float)
    return out.where(hi.notna()).replace(0.0, float("nan")).ffill()
