"""RSI / RSI-SMA crossover.

Conforms to the strategy plug-in contract (RIG.md, module 4):

    signals(bars: pd.DataFrame, **params) -> np.ndarray of -1/0/1

and exposes nothing else. A strategy states an opinion about direction, one
value per bar. It knows nothing about positions, brackets, fills or money;
guard R12 fails the build if this file so much as names those concepts.

RSI is Wilder's, smoothed with `ewm(alpha=1/n, adjust=False)` -- which is
Wilder's recursion exactly, not an approximation of it. It seeds with the
FIRST observation rather than a simple mean of the first n periods, which is
where it departs from the book: the two differ for roughly the first n bars
and converge after. `tests/test_rsi_cross.py` pins this against a hand-written
loop, so the convention is a stated choice and not an accident. The signal is RSI
crossing its own simple moving average, so it is a momentum-of-momentum
reading rather than a level: no 30/70 thresholds are used, and none are
implied. A cross up is +1, a cross down is -1, everything else is 0.
"""
import numpy as np


def signals(bars, rsi_len=14, sma_len=14):
    close = bars['close']

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    drop = (-delta).clip(lower=0.0)

    # Wilder's smoothing. adjust=False makes it the recursive form.
    avg_gain = gain.ewm(alpha=1.0 / rsi_len, adjust=False).mean()
    avg_drop = drop.ewm(alpha=1.0 / rsi_len, adjust=False).mean()

    # A flat window has avg_drop == 0 and no meaningful ratio. 100 is the
    # conventional reading there, and it is the neutral choice for a CROSS
    # signal: both RSI and its average sit at the same value, so nothing fires.
    rs = avg_gain / avg_drop.replace(0.0, np.nan)
    rsi = (100.0 - 100.0 / (1.0 + rs)).fillna(100.0)

    smooth = rsi.rolling(sma_len).mean()

    # .shift(1) reads the PREVIOUS value of the indicator only - never the future.
    prev_rsi = rsi.shift(1)
    prev_smooth = smooth.shift(1)

    cross_up = (rsi > smooth) & (prev_rsi <= prev_smooth)
    cross_down = (rsi < smooth) & (prev_rsi >= prev_smooth)

    out = np.zeros(len(bars), dtype=np.int8)
    out[cross_up.values] = 1
    out[cross_down.values] = -1
    return out
