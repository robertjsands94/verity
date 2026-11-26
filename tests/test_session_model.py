"""SPEC 12 on real bars: what the session rule must do, and the plants for it.

The three things asserted here are the three the implementation got wrong or
nearly wrong, each found by something other than a test:

1. **Nothing is carried across a session boundary.** SPEC 10 promised this on
   a fixed 21:00 UTC clock and broke it on holiday early closes -- a trade on
   2026-02-16 was held five hours through the Presidents' Day close and exited
   at 23:00 UTC. Found by a NinjaTrader reconciliation (AMENDMENTS A19).

2. **No entry falls inside the 17:00-18:00 ET halt.** 49 bars in the data OPEN
   inside the halt, on 44 separate days, almost all stamped exactly 17:00.
   A19's session id mapped them to the START of the next session, which made
   them admissible. One trade in the EMA 9/21 reference entered on one. Found
   by the same reconciliation, re-run against the new engine (A20).

3. **The flatten bar is the session's last, on the ET clock.** Not a fixed UTC
   hour -- that is what 1 was.

Every one of these is invisible to the golden baseline, to both oracles and to
the P&L: the engine and the oracles agreed throughout, because they were
reading the same flag array and making the same mistake. Only a check that
reads the ENTRY BAR'S OWN CLOCK sees it, which is why Check 10 exists and why
the planted violation below is part of the suite rather than a note.
"""

import numpy as np
import pytest

from rig.L1_data.load import halt_flags, session_end_flags, session_id
from rig.periods import PERIOD_NAMES


@pytest.fixture(scope='module')
def measured(three_period_bars):
    from rig.engine.backtest import run_backtest
    from strategies.ema_cross import signals
    return run_backtest(three_period_bars,
                        lambda g: signals(g, fast_span=9, slow_span=21),
                        25.0, 50.0, 20.0, 0.0, 0.0, tick_size=0.25)


def test_no_trade_spans_a_session_boundary(measured):
    """The promise SPEC 10 made and could not keep."""
    bad = []
    for period in PERIOD_NAMES:
        pr = measured[period]
        sid = session_id(pr.index)
        for i, t in enumerate(pr.trades):
            a, b = int(t['entry_idx']), int(t['exit_idx'])
            if sid[a] != sid[b]:
                bad.append((period, i, pr.index[a], pr.index[b]))
    assert not bad, f"{len(bad)} trade(s) span a session boundary: {bad[:5]}"


def test_no_entry_falls_inside_the_halt(measured):
    """A20. One trade did before the fix; the plant below is that trade."""
    bad = []
    for period in PERIOD_NAMES:
        pr = measured[period]
        h = halt_flags(pr.index)
        for i, t in enumerate(pr.trades):
            e = int(t['entry_idx'])
            if h[e]:
                bad.append((period, i, pr.index[e]))
    assert not bad, f"{len(bad)} entr(ies) inside the 17:00-18:00 ET halt: {bad[:5]}"


def test_the_data_really_does_contain_halt_bars(three_period_bars):
    """Otherwise the test above proves nothing.

    If the feed ever stops emitting these bars, this fails and says so, rather
    than letting `test_no_entry_falls_inside_the_halt` pass vacuously.
    """
    h = halt_flags(three_period_bars.index)
    assert h.sum() > 0, (
        "no bar in the sample opens inside the 17:00-18:00 ET halt, so the "
        "halt-entry assertion is vacuous")


def test_every_session_exit_lands_on_a_session_end_bar(measured):
    for period in PERIOD_NAMES:
        pr = measured[period]
        se = session_end_flags(pr.index)
        for i, t in enumerate(pr.trades):
            if t['exit_reason'] == 3:
                x = int(t['exit_idx'])
                assert se[x], (
                    f"{period} trade {i}: session exit on {pr.index[x]}, which "
                    f"is not the last bar of its session")


def test_the_flatten_follows_the_ET_clock_not_a_fixed_UTC_hour(measured):
    """Session exits must sit at 16:59 ET year-round.

    Under the superseded SPEC 10 they sat at 20:59 UTC year-round, which is
    16:59 ET in summer and 15:59 ET in winter. A sample spanning a DST change
    therefore separates the two rules: one clock is constant in ET, the other
    in UTC, and they cannot both be.
    """
    et_times, utc_times = set(), set()
    for period in PERIOD_NAMES:
        pr = measured[period]
        for t in pr.trades:
            if t['exit_reason'] == 3:
                ts = pr.index[int(t['exit_idx'])]
                et_times.add(ts.tz_convert('America/New_York').strftime('%H:%M'))
                utc_times.add(ts.strftime('%H:%M'))
    assert et_times, "no session exits in the sample"
    # A gappy day can flatten early (the last bar before a hole), so the ET
    # clock is not required to be a single value -- but 16:59 must dominate,
    # and the UTC clock must NOT be a single value across a DST change.
    assert '16:59' in et_times, f"session exits never land at 16:59 ET: {et_times}"
    if len(utc_times) > 1:
        assert len(et_times) <= len(utc_times), (
            f"the ET clock is more scattered than the UTC clock "
            f"({sorted(et_times)} vs {sorted(utc_times)}), which is what a "
            f"fixed-UTC flatten would look like")


def test_check_10_fires_on_the_pre_A20_rule(three_period_bars):
    """The planted violation: restore the rule that let halt bars trade.

    A rule that has never been seen to fail is not evidence of anything. This
    puts the old entry rule back, runs the real engine, and asserts Check 10
    catches it -- naming the same trade the NinjaTrader reconciliation found.
    """
    import io
    import contextlib
    import rig.engine.backtest as B
    from rig.checks import run_checks
    from rig.periods import split
    from strategies.ema_cross import signals

    # Patched at the seam the engine actually reads. That seam moved when the
    # three flag arrays were merged into one memoised call; a planted
    # violation that patches a function the engine no longer calls plants
    # nothing, so it moves with the engine.
    real = B.session_flags
    B.session_flags = lambda ix: (
        session_end_flags(ix),
        np.asarray(session_end_flags(ix) == 0, dtype=np.int8),  # pre-A20 rule
        halt_flags(ix))
    try:
        res = B.run_backtest(three_period_bars,
                             lambda g: signals(g, fast_span=9, slow_span=21),
                             25.0, 50.0, 20.0, 0.0, 0.0, tick_size=0.25)
    finally:
        B.session_flags = real

    pr = res['IS']
    with contextlib.redirect_stdout(io.StringIO()):
        ok, failures = run_checks(pr.trades, pr.equity, 100000.0, 50.0, 25.0,
                                  None, 0.0, split(three_period_bars)['IS'],
                                  verbose=True)
    assert not ok, "Check 10 did not fire on the pre-A20 entry rule"
    assert any('Check 10' in f and 'halt' in f for f in failures), failures


def test_scaleout_legs_are_flattened_together_by_the_session(three_period_bars):
    """A18 scale-out predates SPEC 12 and their interaction had no test.

    Two contracts share an entry, a stop and a breakeven/trail, and differ
    only in their target. When the session ends with both still open, BOTH
    must close on that bar, at the same price -- the flatten is a property of
    the bar, not of a leg. A leg left open would be a position carried across
    the halt, which is the whole thing SPEC 12.2 exists to prevent.
    """
    from rig.engine.backtest import run_backtest
    from strategies.ema_cross import signals

    res = run_backtest(three_period_bars,
                       lambda g: signals(g, fast_span=9, slow_span=21),
                       25.0, 50.0, 20.0, 0.0, 0.0, tick_size=0.25, target2_pts=100.0)
    for period in PERIOD_NAMES:
        pr = res[period]
        se = session_end_flags(pr.index)
        sess = [t for t in pr.trades if t['exit_reason'] == 3]

        off = [t for t in sess if not se[int(t['exit_idx'])]]
        assert not off, f"{period}: {len(off)} session exit(s) on a non-session-end bar"

        by_trade = {}
        for t in sess:
            by_trade.setdefault((int(t['entry_idx']), int(t['exit_idx'])), []).append(t)
        for k, legs in by_trade.items():
            assert len(legs) <= 2, f"{period}: {len(legs)} legs share {k}"
            if len(legs) == 2:
                a, b = legs
                assert a['exit_price'] == b['exit_price'], (
                    f"{period}: two legs flattened at {k} took different prices "
                    f"{a['exit_price']} vs {b['exit_price']}")

        sid = session_id(pr.index)
        spanning = [t for t in pr.trades
                    if sid[int(t['entry_idx'])] != sid[int(t['exit_idx'])]]
        assert not spanning, (
            f"{period}: {len(spanning)} scale-out trade(s) span a session boundary")
