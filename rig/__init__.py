"""The rig, as one import.

    from rig import Strategy, run

Everything else in this package is plumbing a strategy file should never have
to open.
"""

from rig.result import HoldoutNotOpenedError, PeriodView, Result
from rig.runner import CheckFailure, run, summary
from rig.strategy import Costs, Strategy, StrategyError

__all__ = ['Strategy', 'Costs', 'StrategyError', 'Result', 'PeriodView',
           'HoldoutNotOpenedError', 'run', 'summary', 'CheckFailure']
