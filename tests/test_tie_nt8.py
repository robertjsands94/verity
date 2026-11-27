"""SPEC 5 (AMENDMENTS A55): a same-bar tie follows NinjaTrader 8's Standard fill order.

A bar on which the stop AND the target are both reached is walked open -> the extreme
NEARER the open -> the other one. The level on the side reached first fills. An open
exactly halfway between the high and the low goes to the low first.

The Truth Suite's tie case (case 8) and tests/fixtures/tie_bar.md both have the low nearer
the open, so they come out as a stop under this rule AND under "a tie is always a stop".
These cases are the ones that tell the two rules apart: the target wins in some of them.

Every case: entry at 100 (bar 1 open), stop 5 points away, target 10 (rig defaults in
tests/truth/cases._exit). Expected values are literals.
"""
from tests.truth.cases import F, _exit


def test_long_tie_high_nearer_open_fills_the_target():
    # open 100: high 111 is 11 away, low 85 is 15 away -> high first -> target 110
    _exit([F, F, (100, 111, 85, 100)], 1, 110.0, 1)


def test_long_tie_low_nearer_open_fills_the_stop():
    # high 111 is 11 away, low 94 is 6 away -> low first -> stop 95
    _exit([F, F, (100, 111, 94, 100)], 1, 95.0, 2)


def test_short_tie_high_nearer_open_fills_the_stop():
    # short: stop 105, target 90. high 106 is 6 away, low 89 is 11 away -> high first -> stop
    _exit([F, F, (100, 106, 89, 100)], -1, 105.0, 2)


def test_short_tie_low_nearer_open_fills_the_target():
    # high 112 is 12 away, low 89 is 11 away -> low first -> target 90
    _exit([F, F, (100, 112, 89, 100)], -1, 90.0, 1)


def test_equidistant_open_goes_low_first():
    # high 111 and low 89 are both 11 away -> low first: a long's stop, a short's target
    _exit([F, F, (100, 111, 89, 100)], 1, 95.0, 2)
    _exit([F, F, (100, 111, 89, 100)], -1, 90.0, 1)
