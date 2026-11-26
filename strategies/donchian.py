"""Donchian channel breakout.

Conforms to the strategy plug-in contract (RIG.md, module 4):

    signals(bars: pd.DataFrame, **params) -> np.ndarray of -1/0/1

A breakout above the highest high of the last N bars is +1; below the lowest
low is -1. The channel is built from the N bars BEFORE the current one
(`.shift(1)`), because a channel that includes today's own high can never be
broken by today's high -- the classic off-by-one that turns this indicator
into a no-op.

Only ONE parameter matters (the lookback), so the second grid slot is unused
and carried as 0.
"""
import numpy as np


def signals(bars, lookback=20, _unused=0):
    n = int(lookback)
    # rolling(n).max() over bars strictly BEFORE this one
    upper = bars['high'].rolling(n).max().shift(1)
    lower = bars['low'].rolling(n).min().shift(1)

    close = bars['close']
    prev = close.shift(1)

    # A cross, not a state: fires on the bar that breaks out, not on every
    # bar that happens to be beyond the channel afterwards.
    up = (close > upper) & (prev <= upper)
    down = (close < lower) & (prev >= lower)

    out = np.zeros(len(bars), dtype=np.int8)
    out[up.values] = 1
    out[down.values] = -1
    return out
