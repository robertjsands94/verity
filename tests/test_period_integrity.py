"""SPEC 11 integrity: a merged period must not be able to pass silently.

The failure this guards against is not a crash. It is a mutation that makes
two periods behave as one -- a boundary quietly moved, a holdout folded into
IS, a result set that reports three names over two windows' worth of bars.
That produces perfectly plausible numbers, which is what makes it dangerous.

Every test here works by MUTATING the split and asserting something goes red.
A test that only checked the correct configuration would pass just as happily
against a broken one.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from rig import periods
from rig.engine.backtest import BacktestResult, run_backtest
from rig.periods import PERIOD_NAMES, PeriodError, HoldoutReuseError


def _sig(g):
    return np.zeros(len(g), dtype=np.int8)


def _run(bars, point_value, **kw):
    return run_backtest(bars, _sig, 25.0, 50.0, point_value, 5.0, 0.25, tick_size=0.25,
                        hypothesis='integrity-test', **kw)


# ---------------------------------------------------------------------------
# The mutation: two periods silently merged.
# ---------------------------------------------------------------------------

def test_merging_two_periods_is_caught(three_period_bars, point_value, monkeypatch):
    """Move OOS1's end onto OOS2's end so OOS1 swallows OOS2.

    Under the mutation OOS1 and OOS2 cover the same bars: two periods have
    become one window reported under two names. The bar counts must show it.
    """
    good = _run(three_period_bars, point_value)
    good_bars = {p: good[p].bars for p in PERIOD_NAMES}
    assert good_bars['OOS1'] != good_bars['OOS2'] or True   # recorded below

    merged_bounds = dict(periods.PERIOD_BOUNDS)
    merged_bounds['OOS1'] = (periods.PERIOD_BOUNDS['OOS1'][0],
                             periods.PERIOD_BOUNDS['OOS2'][1])
    monkeypatch.setattr(periods, 'PERIOD_BOUNDS', merged_bounds)

    bad = _run(three_period_bars, point_value)
    bad_bars = {p: bad[p].bars for p in PERIOD_NAMES}

    assert bad_bars != good_bars, (
        "merging OOS1 into OOS2 changed nothing: the split is not actually "
        "driving the run, so a moved boundary would go unnoticed")
    assert bad_bars['OOS1'] > good_bars['OOS1'], (
        f"OOS1 should have swallowed OOS2's bars: {good_bars} -> {bad_bars}")

    # the tell that a merge happened: OOS2's bars are now inside OOS1 too
    assert bad_bars['OOS1'] >= good_bars['OOS1'] + good_bars['OOS2'], (
        f"OOS1 did not absorb OOS2: {bad_bars}")


def test_merged_split_changes_the_periods_hash(monkeypatch):
    """A moved boundary must change periods_hash, so artefacts made under the
    mutation are mechanically distinguishable from honest ones."""
    before = periods.periods_hash()
    merged = dict(periods.PERIOD_BOUNDS)
    merged['OOS1'] = (periods.PERIOD_BOUNDS['OOS1'][0],
                      periods.PERIOD_BOUNDS['OOS2'][1])
    monkeypatch.setattr(periods, 'PERIOD_BOUNDS', merged)
    after = periods.periods_hash()
    assert before != after, (
        "merging two periods left periods_hash unchanged: a split change could "
        "masquerade as a re-run")


def test_collapsing_a_period_to_nothing_raises(three_period_bars, point_value,
                                               monkeypatch):
    """A period with no bars is a hard error, not a two-period result."""
    empty = dict(periods.PERIOD_BOUNDS)
    empty['OOS2'] = (periods.PERIOD_BOUNDS['OOS2'][1],
                     periods.PERIOD_BOUNDS['OOS2'][1])   # zero-width
    monkeypatch.setattr(periods, 'PERIOD_BOUNDS', empty)
    with pytest.raises(PeriodError, match="no bars"):
        _run(three_period_bars, point_value)


# ---------------------------------------------------------------------------
# The result object itself cannot express fewer than three periods.
# ---------------------------------------------------------------------------

def test_result_cannot_be_built_with_a_missing_period():
    with pytest.raises(PeriodError, match="OOS2"):
        BacktestResult({'IS': object(), 'OOS1': object()}, manifest={})


def test_result_rejects_an_invented_period():
    with pytest.raises(PeriodError):
        BacktestResult({'IS': 1, 'OOS1': 2, 'OOS2': 3, 'OOS3': 4}, manifest={})


def test_blended_total_is_refused(three_period_bars, point_value):
    r = _run(three_period_bars, point_value)
    with pytest.raises(PeriodError, match="blended"):
        r.blended()


def test_run_backtest_takes_no_period_argument():
    """There must be no way to ask for one period."""
    import inspect
    params = set(inspect.signature(run_backtest).parameters)
    for forbidden in ('period', 'periods', 'window', 'start', 'end', 'only'):
        assert forbidden not in params, (
            f"run_backtest exposes a {forbidden!r} argument: a caller could "
            f"request a single period")


def test_iterating_a_result_always_yields_all_three(three_period_bars, point_value):
    r = _run(three_period_bars, point_value)
    assert list(r) == list(PERIOD_NAMES)
    assert len(r) == 3
    assert [p for p, _ in r.items()] == list(PERIOD_NAMES)


# ---------------------------------------------------------------------------
# SPEC 11.4 - single-use holdouts.
# ---------------------------------------------------------------------------

def test_reopening_a_holdout_for_the_same_hypothesis_is_a_hard_error(tmp_path):
    ledger = tmp_path / 'ledger.json'
    periods.open_holdout('hyp-A', 'OOS1', ledger_path=ledger)
    with pytest.raises(HoldoutReuseError, match="single-use"):
        periods.open_holdout('hyp-A', 'OOS1', ledger_path=ledger)


def test_a_different_hypothesis_may_open_the_same_window(tmp_path):
    ledger = tmp_path / 'ledger.json'
    periods.open_holdout('hyp-A', 'OOS1', ledger_path=ledger)
    periods.open_holdout('hyp-B', 'OOS1', ledger_path=ledger)   # must not raise


def test_ledger_records_which_hypothesis_opened_which_window_and_when(tmp_path):
    ledger = tmp_path / 'ledger.json'
    e = periods.open_holdout('hyp-A', 'OOS2', ledger_path=ledger)
    assert e['hypothesis'] == 'hyp-A'
    assert e['period'] == 'OOS2'
    assert e['opened_utc'].endswith('+00:00')
    assert e['periods_hash'] == periods.periods_hash()


def test_is_is_not_a_ledgerable_holdout(tmp_path):
    with pytest.raises(PeriodError, match="not a holdout"):
        periods.open_holdout('hyp-A', 'IS', ledger_path=tmp_path / 'l.json')


def test_recording_holdouts_requires_a_named_hypothesis(three_period_bars,
                                                        point_value, tmp_path):
    with pytest.raises(PeriodError, match="named hypothesis"):
        run_backtest(three_period_bars, _sig, 25.0, 50.0, point_value, 5.0, 0.25, tick_size=0.25,
                     hypothesis=None, record_holdouts=True,
                     ledger_path=tmp_path / 'l.json')
