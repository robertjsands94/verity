"""The engine against the hand arithmetic in tests/fixtures/tie_bar.md.

One tied bar. SPEC 5 (A55) walks it in NT8's order: its low is nearer the open,
so the stop is reached first and the bar is a LOSS -- policy, not a parameter -- so the
`stop` row of the fixture's TRADES table is the only outcome the engine may
produce. The `target` row is kept in the markdown as the arithmetic of the
outcome SPEC 5 refuses, and this file asserts the engine does NOT produce it.
If the engine and the markdown disagree, one of them is wrong, and it is not
automatically the markdown.

The frame is built with the hand bars in OOS1 and the other two periods padded
with three flat bars each: CONSTITUTION R13 leaves no way to run one period, so
a test that cares about one declares all three and makes two trivial.
"""

import os
import re
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from rig.engine.backtest import run_backtest
from rig.periods import PERIOD_BOUNDS
from rig.paths import SYMBOLOGY

FIXTURE = os.path.join(os.path.dirname(__file__), 'fixtures', 'tie_bar.md')
TOL = 1e-9


def _table(md, name):
    m = re.search(rf'<!-- BEGIN {name} -->(.*?)<!-- END {name} -->', md, re.S)
    assert m, f"fixture is missing the {name} table"
    rows = [ln.strip('|').split('|') for ln in m.group(1).strip().splitlines()
            if ln.strip().startswith('|')]
    header = [c.strip() for c in rows[0]]
    return [dict(zip(header, [c.strip() for c in r])) for r in rows[2:]]


def _kv(md, name):
    return {r['name']: float(r['value']) for r in _table(md, name)}


@pytest.fixture(scope='module')
def md():
    with open(FIXTURE) as f:
        return f.read()


@pytest.fixture(scope='module')
def params(md):
    return _kv(md, 'PARAMS')


@pytest.fixture(scope='module')
def frame(md):
    """The hand bars in OOS1; IS and OOS2 padded flat and trivially short."""
    bars = _table(md, 'BARS')
    hand = pd.DataFrame({
        'open': [float(b['open']) for b in bars],
        'high': [float(b['high']) for b in bars],
        'low': [float(b['low']) for b in bars],
        'close': [float(b['close']) for b in bars],
        'signal': [int(b['signal']) for b in bars],
    }, index=pd.DatetimeIndex([b['timestamp'] for b in bars]).tz_localize('UTC'))

    def pad(period, n=3):
        start = pd.Timestamp(PERIOD_BOUNDS[period][0], tz='UTC') + pd.Timedelta(hours=13)
        idx = pd.date_range(start, periods=n, freq='1min')
        return pd.DataFrame({'open': 20000.0, 'high': 20000.0, 'low': 20000.0,
                             'close': 20000.0, 'signal': 0}, index=idx)

    return pd.concat([pad('IS'), hand, pad('OOS2')]).sort_index(), len(hand)


def _run(frame_and_n, params):
    f, n = frame_and_n
    r = run_backtest(f, lambda g: g['signal'].values.astype(np.int8),
                     params['stop_pts'], params['target_pts'],
                     params['point_value'], params['commission'],
                     params['slippage'], tick_size=0.25, hypothesis='tie-fixture')
    assert r['OOS1'].bars == n, "the hand bars must be the entirety of OOS1"
    return r


def test_point_value_matches_symbology(params):
    """R1c: the fixture may not carry its own contract size."""
    with open(SYMBOLOGY) as fh:
        assert params['point_value'] == yaml.safe_load(fh)['NQ']['point_value']


def test_fixture_bar_2_really_is_a_tie(md, params):
    """Assert the tie by arithmetic, not by asking the engine.

    If this stops holding, every expectation below is testing nothing.
    """
    bars = _table(md, 'BARS')
    entry_open = float(bars[1]['open'])
    fill = entry_open + params['slippage']            # SPEC 2, 9: long entry
    stop = fill - params['stop_pts']
    target = fill + params['target_pts']

    tied = bars[2]
    assert float(tied['low']) <= stop, "bar 2 low does not reach the stop"
    assert float(tied['high']) >= target, "bar 2 high does not reach the target"

    # and bar 1, the entry bar, must NOT exit: SPEC 3 evaluates its close only
    c = float(bars[1]['close'])
    assert stop < c < target, "entry bar closes beyond a level; it would exit there"

    # exactly one tie: no other non-entry bar touches both
    for i, b in enumerate(bars):
        if i in (0, 1, 2):
            continue
        both = float(b['low']) <= stop and float(b['high']) >= target
        assert not both, f"bar {i} is a second tie; the fixture is not minimal"


def test_engine_matches_hand_arithmetic(md, params, frame):
    """The tied bar resolves to the fixture's `stop` row, field by field."""
    expected = {r['resolution']: r for r in _table(md, 'TRADES')}['stop']
    trades = _run(frame, params)['OOS1'].trades

    assert len(trades) == 1, f"expected exactly 1 trade, got {len(trades)}"
    t = trades[0]
    for field in ('signal_idx', 'entry_idx', 'exit_idx', 'exit_reason', 'direction'):
        assert int(t[field]) == int(expected[field]), (
            f"{field} engine={int(t[field])} hand={expected[field]}")
    for field in ('entry_price', 'exit_price', 'r_multiple', 'pnl_dollars'):
        assert abs(float(t[field]) - float(expected[field])) < TOL, (
            f"{field} engine={float(t[field])} hand={expected[field]}")


def test_the_tie_is_a_loss_and_not_the_target(md, params, frame):
    """Guard against a vacuous pass.

    The two hand rows differ, so matching `stop` is a real claim. This asserts
    the engine did not produce the `target` row -- the outcome SPEC 5 forbids.
    """
    rows = {r['resolution']: r for r in _table(md, 'TRADES')}
    assert int(rows['stop']['exit_reason']) != int(rows['target']['exit_reason']), \
        "the fixture's two rows are identical; matching one proves nothing"

    t = _run(frame, params)['OOS1'].trades[0]
    assert int(t['exit_reason']) == 2, "the tied bar did not exit as a stop"
    assert float(t['pnl_dollars']) < 0, "SPEC 5: this tie reaches the stop first"
    assert float(t['pnl_dollars']) != float(rows['target']['pnl_dollars'])


def test_tie_count_reports_the_tie(md, params, frame):
    """tie_count survives as a diagnostic. Nothing branches on it."""
    want = _kv(md, 'SENSITIVITY')
    pr = _run(frame, params)['OOS1']
    assert pr.tie_count == int(want['tie_count'])
    assert abs(pr.net_pnl - want['net_stop']) < TOL
