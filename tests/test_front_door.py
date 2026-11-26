"""The front door: `run()` returns IS, and a holdout costs something to open.

Two things are defended here, and only these two are worth this many tests.

**A run cannot produce OOS numbers.** Not "does not by default" -- cannot.
Several plausible ways of getting at them are planted below and each one has to
raise. If someone later adds a convenience that makes any of these return a
number, the tests say so.

**A spent holdout stays spent.** The same (hypothesis, window) pair opened
twice is a hard error, and the error happens BEFORE the numbers are handed
over, so a caller cannot read the result and then discover the write failed.
"""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from rig.periods import HoldoutReuseError, PeriodError
from rig import HoldoutNotOpenedError, Strategy, run
from rig.strategy import Costs, StrategyError
from strategies.ema_cross import signals as ema_cross
from rig.paths import SYMBOLOGY


@pytest.fixture(scope='module')
def data_path(three_period_bars, tmp_path_factory):
    """The synthetic three-period frame, on disk, so run() can load it.

    A `contract` column is added because the real series is concatenated
    front-month contracts and `load_raw(keep_contract=True)` requires one.
    A single value means one segment, which is what a synthetic frame is.
    """
    p = tmp_path_factory.mktemp('rig') / 'bars.parquet'
    df = three_period_bars.copy()
    df['contract'] = 'SYNTH'
    df.to_parquet(p)
    return str(p)


@pytest.fixture(scope='module')
def strategy():
    return Strategy(name='front-door-test',
                    signals=lambda bars: ema_cross(bars, 9, 21),
                    stop_pts=25, target_pts=100, instrument='NQ',
                    costs='costed', overlay=None)


@pytest.fixture(scope='module')
def is_result(strategy, data_path):
    return run(strategy, data_path=data_path, verbose=False)


# ---------------------------------------------------------------------------
# run(strategy) returns IS. The planted attempts.
# ---------------------------------------------------------------------------

def test_an_is_run_holds_only_is(is_result):
    assert is_result.periods == ('IS',)
    assert is_result.IS.n_trades > 0, "vacuous: the fixture produced no IS trades"
    assert is_result.opened == ()


@pytest.mark.parametrize('period', ['OOS1', 'OOS2'])
def test_reading_a_holdout_attribute_raises(is_result, period):
    """PLANTED ATTEMPT 1 -- the obvious one."""
    with pytest.raises(HoldoutNotOpenedError, match='single-use'):
        getattr(is_result, period)


@pytest.mark.parametrize('period', ['OOS1', 'OOS2'])
def test_indexing_a_holdout_raises(is_result, period):
    """PLANTED ATTEMPT 2 -- around the property, through __getitem__."""
    with pytest.raises(HoldoutNotOpenedError):
        is_result[period]


def test_iterating_the_result_never_yields_a_holdout(is_result):
    """PLANTED ATTEMPT 3 -- take whatever it has and loop over it."""
    assert [p for p, _ in is_result.items()] == ['IS']
    assert list(is_result.periods) == ['IS']


def test_the_holdout_numbers_are_not_in_the_object_at_all(is_result):
    """PLANTED ATTEMPT 4 -- go under the front door.

    The refusal is not a locked attribute over data that is present. The views
    were never built, so there is nothing in the object's own state to reach.
    """
    from rig.result import PeriodView

    views = [v for v in vars(is_result).values() if isinstance(v, dict)
             and any(isinstance(x, PeriodView) for x in v.values())]
    assert views, "vacuous: found no view dict to inspect"
    for d in views:
        holdouts = sorted(set(d) & {'OOS1', 'OOS2'})
        assert holdouts == [], f"holdout view(s) {holdouts} are still stored"

    # and nothing anywhere in the object is a holdout's PeriodView
    stray = [k for k, v in vars(is_result).items()
             if isinstance(v, PeriodView) and v.period != 'IS']
    assert stray == [], f"a holdout PeriodView is reachable at {stray}"

    # The manifest still DECLARES all three windows -- that is the SPEC 11
    # split, which is public. What it must not carry is any of their numbers.
    assert set(is_result.manifest['spec_11_periods']) == {'IS', 'OOS1', 'OOS2'}
    assert not any(k in is_result.manifest for k in ('net_pnl', 'trades', 'equity'))


def test_to_parquet_writes_only_the_periods_held(is_result, tmp_path):
    """PLANTED ATTEMPT 5 -- persist it and read the holdout back off disk."""
    out = tmp_path / 'r.parquet'
    is_result.to_parquet(out)
    back = pd.read_parquet(out)
    assert list(back['period']) == ['IS']


def test_blended_is_still_refused(is_result):
    with pytest.raises(PeriodError, match='SPEC 11'):
        is_result.blended()


# ---------------------------------------------------------------------------
# Opening a holdout takes both arguments.
# ---------------------------------------------------------------------------

def test_open_holdout_without_hypothesis_raises(strategy, data_path):
    with pytest.raises(PeriodError, match='hypothesis'):
        run(strategy, open_holdout='OOS1', data_path=data_path, verbose=False)


def test_hypothesis_without_open_holdout_raises(strategy, data_path):
    """Naming a hypothesis must not quietly do an IS run under a name."""
    with pytest.raises(PeriodError, match='open_holdout'):
        run(strategy, hypothesis='h', data_path=data_path, verbose=False)


def test_is_is_not_openable(strategy, data_path):
    with pytest.raises(PeriodError, match='not a holdout'):
        run(strategy, open_holdout='IS', hypothesis='h',
            data_path=data_path, verbose=False)


# ---------------------------------------------------------------------------
# A holdout is spent once.
# ---------------------------------------------------------------------------

def test_opening_a_holdout_returns_it_and_ledgers_it(strategy, data_path, tmp_path):
    ledger = tmp_path / 'ledger.json'
    r = run(strategy, open_holdout='OOS1', hypothesis='hyp-A',
            ledger_path=ledger, data_path=data_path, verbose=False)
    assert r.periods == ('IS', 'OOS1')
    assert r.opened == ('OOS1',)
    assert r.OOS1.period == 'OOS1'
    assert ledger.exists(), "the window was opened without a ledger entry"

    # the OTHER holdout is still shut
    with pytest.raises(HoldoutNotOpenedError):
        r.OOS2


def test_the_same_hypothesis_cannot_reopen_the_same_window(strategy, data_path,
                                                           tmp_path):
    """THE repeat call. Hard error, per SPEC 11 clause 4."""
    ledger = tmp_path / 'ledger.json'
    run(strategy, open_holdout='OOS1', hypothesis='hyp-B',
        ledger_path=ledger, data_path=data_path, verbose=False)

    with pytest.raises(HoldoutReuseError, match='single-use'):
        run(strategy, open_holdout='OOS1', hypothesis='hyp-B',
            ledger_path=ledger, data_path=data_path, verbose=False)


def test_a_refused_reopen_yields_no_numbers(strategy, data_path, tmp_path):
    """The error must land instead of the result, not alongside it."""
    ledger = tmp_path / 'ledger.json'
    run(strategy, open_holdout='OOS2', hypothesis='hyp-C',
        ledger_path=ledger, data_path=data_path, verbose=False)
    result = None
    try:
        result = run(strategy, open_holdout='OOS2', hypothesis='hyp-C',
                     ledger_path=ledger, data_path=data_path, verbose=False)
    except HoldoutReuseError:
        pass
    assert result is None, "a refused reopen still returned a Result"


def test_a_different_hypothesis_may_open_the_same_window(strategy, data_path,
                                                         tmp_path):
    """The ledger is per (hypothesis, window). A new question gets a look."""
    ledger = tmp_path / 'ledger.json'
    run(strategy, open_holdout='OOS1', hypothesis='hyp-D',
        ledger_path=ledger, data_path=data_path, verbose=False)
    r = run(strategy, open_holdout='OOS1', hypothesis='hyp-E',
            ledger_path=ledger, data_path=data_path, verbose=False)
    assert r.OOS1.period == 'OOS1'


# ---------------------------------------------------------------------------
# R7 survives the convenience layer.
# ---------------------------------------------------------------------------

def test_costs_cannot_be_omitted():
    with pytest.raises(TypeError):
        Strategy(name='x', signals=lambda b: None, stop_pts=25, target_pts=100,
                 instrument='NQ', overlay=None)


def test_there_is_no_default_cost_profile():
    with pytest.raises(StrategyError, match='no cost profile'):
        Costs.profile('NQ', 'default')


def test_a_named_profile_is_the_symbology_numbers():
    import yaml
    book = yaml.safe_load(open(SYMBOLOGY))['NQ']['costs']['costed']
    c = Costs.profile('NQ', 'costed')
    assert (c.commission, c.slippage) == (book['commission'], book['slippage'])


def test_costs_has_no_defaults_of_its_own():
    with pytest.raises(TypeError):
        Costs(commission=5.0)


def test_run_refuses_something_that_is_not_a_strategy(data_path):
    with pytest.raises(TypeError, match='Strategy'):
        run({'name': 'dict'}, data_path=data_path, verbose=False)


# ---------------------------------------------------------------------------
# The control arm's seed must be stable across processes.
# ---------------------------------------------------------------------------

