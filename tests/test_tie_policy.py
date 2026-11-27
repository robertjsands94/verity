"""SPEC 5 is policy, not a parameter.

A bar that touches both the stop and the target is resolved one way only: NT8's
Standard fill order (A55; see test_tie_nt8.py). There is no argument that selects
another resolution, no counterfactual net, and no check
that gates a config on tie sensitivity. What survives is `tie_count`: a
diagnostic saying how many exits the rule decided.

This file defends the absence. A tie-resolution knob is the kind of thing that
gets re-added as a convenience, so the tests below fail if one comes back.
"""

import inspect
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from rig import checks
from rig.L4_metrics.stats import tie_positions
from rig.engine.backtest import PeriodResult, _tie_indices, run_backtest
from rig.periods import PERIOD_NAMES, split
from strategies.ema_cross import signals as strategy_signals


def _run(bars, point_value, fast=9, slow=21):
    return run_backtest(bars, lambda g: strategy_signals(g, fast, slow),
                        25.0, 100.0, point_value, 5.0, 0.25, tick_size=0.25,
                        hypothesis='tie-policy')


# ---------------------------------------------------------------------------
# The knob is gone and may not come back.
# ---------------------------------------------------------------------------

def test_run_backtest_has_no_tie_resolution_parameter():
    params = inspect.signature(run_backtest).parameters
    assert 'tie_resolution' not in params, (
        "run_backtest grew a tie_resolution parameter. SPEC 5 is policy: a "
        "same-bar tie follows NT8's fill order and there is no second resolution to select.")


def test_passing_a_tie_resolution_is_a_type_error(three_period_bars, point_value):
    """A caller that still thinks it can choose gets an error, not a silent no-op."""
    with pytest.raises(TypeError):
        run_backtest(three_period_bars, lambda g: strategy_signals(g, 9, 21),
                     25.0, 100.0, point_value, 5.0, 0.25, tick_size=0.25,
                     hypothesis='tie-policy', tie_resolution='target')


def test_period_result_exposes_no_counterfactual(three_period_bars, point_value):
    """net_stop / net_target / tie_delta / tie_fragility / verdict_flips are gone.

    They only meant something while there were two resolutions to compare.
    """
    r = _run(three_period_bars, point_value)
    pr = r['IS']
    for gone in ('net_stop', 'net_target', 'tie_delta', 'tie_fragility',
                 'verdict_flips'):
        assert not hasattr(pr, gone), (
            f"PeriodResult.{gone} is back. It describes a coin flip SPEC 5 "
            f"does not have.")
    assert 'tie_count' in PeriodResult.__slots__


def test_run_checks_has_no_tie_gate():
    """Check 9 was the tie-sensitivity gate, withdrawn by A12.

    The NUMBER is retired, not just the gate: A20 added a halt check and
    numbered it 10 rather than reusing 9, so this assertion keeps its exact
    original force. Checks 1-8 must all still be present.
    """
    params = inspect.signature(checks.run_checks).parameters
    for gone in ('survives_002', 'verdict_flips'):
        assert gone not in params, (
            f"run_checks grew {gone} back; that is the Check 9 tie gate.")
    src = inspect.getsource(checks.run_checks)
    assert 'Check 9' not in src, "a ninth check reappeared in run_checks"
    for n in range(1, 9):
        assert f'Check {n}' in src, f"Check {n} went missing from the suite"


# ---------------------------------------------------------------------------
# The diagnostic that remains must stay honest.
# ---------------------------------------------------------------------------

def test_engine_tie_count_agrees_with_l4_metrics(three_period_bars, point_value):
    """engine/backtest.py duplicates tie detection to respect the RIG layering.

    Duplication is only safe while the two agree, so that is asserted rather
    than assumed.
    """
    r = _run(three_period_bars, point_value)
    frames = split(three_period_bars)
    for p in PERIOD_NAMES:
        f = frames[p]
        hi, lo, cl = f['high'].values, f['low'].values, f['close'].values
        mine = _tie_indices(r[p].trades, hi, lo, 0.25)
        theirs = tie_positions(r[p].trades, hi, lo, 0.25)
        assert mine == theirs, (
            f"{p}: engine tie indices {mine[:5]} != L4_metrics {theirs[:5]}")
        assert r[p].tie_count == len(theirs)


def test_tie_count_does_not_gate_anything(three_period_bars, point_value):
    """A config with ties still passes all eight checks. tie_count reports; it
    does not judge."""
    r = _run(three_period_bars, point_value)
    f = split(three_period_bars)['IS']
    pr = r['IS']
    ok, fails = checks.run_checks(pr.trades, pr.equity, 100000.0, 100.0, 25.0,
                                  None, 0.25, f, verbose=False)
    assert ok, fails
