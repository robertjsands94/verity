"""EMA crossover.

Conforms to the strategy plug-in contract (RIG.md, module 4):

    signals(bars: pd.DataFrame, **params) -> np.ndarray of -1/0/1

and exposes nothing else. A strategy states an opinion about direction, one
value per bar. It knows nothing about positions, brackets, fills or money;
guard R12 fails the build if this file so much as names those concepts.
"""
import numpy as np
import pandas as pd
from numba import njit


@njit(cache=True)
def _ema(x, span):
    # NinjaTrader 8's EMA, operation for operation (A52): seed on the first
    # close, then x*k + (1-k)*prev. pandas ewm(adjust=False) is the same
    # recursion rounded in a different order, and at an exact fast==slow tie
    # that rounding decides whether a cross fired.
    k = 2.0 / (1 + span)
    k2 = 1 - (2.0 / (1 + span))
    out = np.empty(len(x))
    if len(x) == 0:
        return out
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = x[i] * k + k2 * out[i - 1]
    return out


def ema(close, span):
    """EMA of a close Series, NT8 arithmetic, returned on the same index."""
    return pd.Series(_ema(close.to_numpy(np.float64), int(span)), index=close.index)


def signals(bars, fast_span=9, slow_span=21):
    fast = ema(bars['close'], fast_span)
    slow = ema(bars['close'], slow_span)

    # .shift(1) reads the PREVIOUS value of the indicator only - never the future.
    prev_fast = fast.shift(1)
    prev_slow = slow.shift(1)

    cross_up = (fast > slow) & (prev_fast <= prev_slow)
    cross_down = (fast < slow) & (prev_fast >= prev_slow)

    out = np.zeros(len(bars), dtype=np.int8)
    out[cross_up] = 1
    out[cross_down] = -1
    return out
