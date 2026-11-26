"""Shared fixtures.

The important one is `three_period_bars`. CONSTITUTION R13 leaves no way to
run the engine on a single undivided series, so a test that wants to exercise
one period does what the rule requires: it declares a frame spanning all
three declared periods, with two of them made trivially short. The engine
still returns three results; the test reads the one it cares about.

Every timestamp here is derived from periods.py. R13b forbids restating a
boundary date in a second file, and a fixture is not an exception -- a fixture
with its own hard-coded dates is exactly the copy that goes stale when a
boundary moves.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from rig.periods import PERIOD_BOUNDS, PERIOD_NAMES  # noqa: E402
from rig.paths import SYMBOLOGY

# Bars per period in the synthetic fixture. IS carries the signal; the two
# holdouts are present so the shape is legal, and deliberately too short to
# produce anything interesting.
IS_BARS = 60000
SHORT_BARS = 120


def _session_minutes(start, n):
    """`n` consecutive 1-minute bars starting at 13:00 UTC on `start`.

    Kept inside the session window (SPEC 7) so the bars can actually hold
    entries rather than being discarded by the session filter.
    """
    day = pd.Timestamp(start, tz='UTC')
    # OOS1 opens on a Saturday and OOS2 on a Sunday. No session exists there
    # (A54), so bars there could hold no entry: start on the next weekday.
    if day.dayofweek >= 5:
        day += pd.Timedelta(days=7 - day.dayofweek)
    return pd.date_range(day + pd.Timedelta(hours=13), periods=n, freq='1min')


def _ohlc(idx, seed):
    """A deterministic random walk sized to exercise the contested SPEC clauses.

    The volatility is chosen so that stops, targets, session exits, same-bar
    ties and entry-bar exits all actually occur -- test_vec_parity's
    anti-vacuity test asserts exactly that, and a quieter series would let the
    parity suite pass without reaching the clauses it claims to test.
    """
    rng = np.random.default_rng(seed)
    step = rng.normal(0, 6.0, len(idx))
    # Fat tails: ~1 bar in 40 jumps far enough in one bar to close beyond a
    # 25-point stop, which is what makes SPEC 3's entry-bar close-only rule
    # reachable at all. Without these the parity suite never tests that clause.
    jump = rng.random(len(idx)) < 0.025
    step[jump] += rng.normal(0, 45.0, int(jump.sum()))
    close = 15000 + np.cumsum(step)
    wick = np.abs(rng.normal(0, 12.0, len(idx)))
    # A same-bar stop/target tie (SPEC 5) needs one bar to span both levels --
    # for the reference bracket that is a 125-point range. These wide-range
    # bars are what make SPEC 5's tie precedence reachable by the parity suite.
    wide = rng.random(len(idx)) < 0.02
    wick[wide] += np.abs(rng.normal(0, 90.0, int(wide.sum())))
    high = close + wick
    low = close - wick
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum.reduce([high, open_, close])
    low = np.minimum.reduce([low, open_, close])
    return pd.DataFrame(
        {'open': open_, 'high': high, 'low': low, 'close': close,
         'volume': np.full(len(idx), 100, dtype='int64')},
        index=idx)


@pytest.fixture(scope='session')
def three_period_bars():
    """A frame that spans IS, OOS1 and OOS2 as declared in periods.py.

    OOS1 and OOS2 get SHORT_BARS bars each -- legal, and trivially short.
    """
    sizes = {'IS': IS_BARS, 'OOS1': SHORT_BARS, 'OOS2': SHORT_BARS}
    parts = []
    for i, name in enumerate(PERIOD_NAMES):
        start = PERIOD_BOUNDS[name][0]
        parts.append(_ohlc(_session_minutes(start, sizes[name]), seed=17 + i))
    return pd.concat(parts).sort_index()


@pytest.fixture(scope='session')
def point_value():
    with open(SYMBOLOGY) as f:
        return yaml.safe_load(f)['NQ']['point_value']
