"""`run(strategy)` -- the front door.

One file, press run, get a result. The result is **IS**.

That last sentence is the whole design. QuantConnect lets you press run as
often as you like on whatever window you like; this rig deliberately does not,
because SPEC 11 makes the split mandatory and clause 4 makes OOS1 and OOS2
single-use per hypothesis. A one-press runner that quietly opened the holdouts
on every run would destroy the thing the rig exists for. So:

    run(strategy)                                   -> IS. Nothing else.
    run(strategy, open_holdout='OOS1',
        hypothesis='prereg-006')                    -> IS + OOS1, ledgered, once.

Opening a holdout takes BOTH arguments. Either alone is an error, because
either alone is a mistake: a window opened without a named hypothesis cannot be
recorded against anything, and a hypothesis named without a window opened is a
caller who thinks something happened that did not.

What this hides is plumbing -- loading the frame, splitting it, wiring costs,
assembling metrics. What it does not hide is discipline: every accessible
period is put through all eight checks and a failure raises rather than
returning a number with an asterisk.
"""

import numpy as np

from rig.L1_data.load import load_raw
from rig.checks import run_checks
from rig.engine.backtest import run_backtest, segment_ends
# Imported under another name on purpose: `open_holdout` is also the name of
# run()'s parameter, and the two shadowing each other is exactly the kind of
# bug that would silently skip writing the ledger entry.
from rig.periods import FINAL_NAME, HOLDOUTS, PERIOD_NAMES, PeriodError, split
from rig.periods import open_holdout as write_ledger_entry
from rig.result import STARTING_CASH, Result, PeriodView
from rig.strategy import Strategy

DATA_PATH = 'data/candle data/NQ_raw.parquet'


class CheckFailure(RuntimeError):
    """One or more of the eight checks failed on a period of this run.

    Raised, not returned. A trade set that fails a check is not a weaker
    result; the checks are what makes it a result at all.
    """


def _validate_holdout_request(open_holdout, hypothesis):
    """BOTH arguments or neither. Nothing in between."""
    if open_holdout is None and hypothesis is None:
        return None
    if open_holdout is None:
        raise PeriodError(
            f"hypothesis={hypothesis!r} was given but open_holdout was not. "
            f"Naming a hypothesis does not open a window. If you meant to "
            f"spend one, say which:\n"
            f"    run(strategy, open_holdout='OOS1', hypothesis={hypothesis!r})\n"
            f"If you meant an IS run, pass neither -- an IS run is not "
            f"ledgered and needs no hypothesis.")
    if hypothesis is None:
        raise PeriodError(
            f"open_holdout={open_holdout!r} was given but hypothesis was not. "
            f"SPEC 11 clause 4: the ledger records WHICH hypothesis spent "
            f"which window, and an unattributed entry protects nothing. "
            f"Name it:\n"
            f"    run(strategy, open_holdout={open_holdout!r}, "
            f"hypothesis='what you are testing')")
    if open_holdout == FINAL_NAME:
        raise PeriodError(
            "the final holdout is not opened by run(). It is evaluated once, "
            "for one frozen strategy, by rig.final.evaluate_final(), which "
            "ledgers the commit, data and search size first (SPEC 11.6).")
    if open_holdout not in HOLDOUTS:
        raise PeriodError(
            f"{open_holdout!r} is not a holdout; expected one of {HOLDOUTS}. "
            f"IS is not opened -- it is re-runnable by construction and is "
            f"what run() returns anyway.")
    return open_holdout


def simulate(strategy, df, starting_cash=STARTING_CASH, hypothesis=None):
    """Bars -> a BacktestResult. The ONLY place a Strategy meets the engine.

    Every caller in the repo -- one run, or a 252-config grid -- comes through
    here, so a config swept in a grid and the same config run on its own are
    not merely expected to agree: there is no second path on which they could
    disagree.
    """
    c = strategy.resolved_costs
    return run_backtest(
        df, strategy.signals, float(strategy.stop_pts), float(strategy.target_pts),
        strategy.point_value, c.commission, c.slippage,
        hypothesis=hypothesis, starting_cash=starting_cash,
        **engine_kwargs(strategy))


def engine_kwargs(strategy):
    """Every Strategy-derived engine keyword, in ONE place (A82). rig/runner.py's simulate() and rig/final.py's FINAL
    evaluation both pass exactly this, so a strategy option can never reach one path and silently miss the other
    (the FINAL-F4 bug: rig/final.py had its own partial list and dropped flat_at / candle_stop / ber_k / stop_entry)."""
    return dict(
        be_trigger_pts=strategy.be_trigger_pts,
        be_offset_pts=strategy.be_offset_pts,
        trail_pts=strategy.trail_pts,
        exit_on_opposite=int(bool(strategy.exit_on_opposite)),
        atr_len=int(strategy.atr_len), tick_size=strategy.tick_size,
        target2_pts=float(strategy.target2_pts),
        struct_trail=strategy.struct_trail,
        long_only=int(bool(strategy.long_only)),
        step_trigger_pts=float(strategy.step_trigger_pts),
        step_trail_pts=float(strategy.step_trail_pts),
        lock_ladder=tuple(strategy.lock_ladder),
        close_be=tuple(strategy.close_be),
        ha_rr=float(strategy.ha_stop_rr), runner=int(bool(strategy.runner)),
        cstop=tuple(strategy.candle_stop), runner_keep=float(strategy.runner_keep),
        day_caps=tuple(strategy.day_caps), or_stop=tuple(strategy.or_stop), time_exit=int(strategy.time_exit), stop_entry=tuple(strategy.stop_entry), ber_k=float(strategy.ber_k), trk_k=float(strategy.trk_k),
        ctime_exit=tuple(strategy.ctime_exit), fvg_levels=tuple(strategy.fvg_levels),
        pivot_target=int(strategy.pivot_target), limit_entry=int(strategy.limit_entry), nt8_stop=tuple(strategy.nt8_stop),
        pb1=tuple(strategy.pb1), pb1_half=float(strategy.pb1_half), lsx=tuple(strategy.lsx), imp=tuple(strategy.imp),
        flat_at=int(strategy.flat_at))


def assemble(strategy, bt, frames, periods, starting_cash=STARTING_CASH,
             event_positions=None):
    """BacktestResult -> checked PeriodViews, for the periods named.

    Returns `(views, failures)`. The eight checks run on every period assembled,
    always; what differs between callers is the POLICY on failure, which is
    theirs to apply:

      run()      raises. A single run that fails a check is not a result.
      run_grid() records a CHECK-FAILED row and excludes the period.

    Splitting it this way is what lets the grid and a single run share one code
    path without the grid needing a "don't raise" flag threaded through it.
    """
    c = strategy.resolved_costs
    views, failures = {}, {}
    for p in periods:
        f = frames[p].drop(columns=['contract'], errors='ignore')
        pv = PeriodView(bt[p], f, strategy, starting_cash=starting_cash,
                        event_positions=(event_positions or {}).get(p))
        scale = None
        if strategy.atr_len:
            # The same per-segment scale run_backtest handed the kernel
            # (AMENDMENTS A16), so the checks assert ATR distances, not points.
            from rig.engine.backtest import _contract_segments, _stop_scale
            scale = np.concatenate([_stop_scale(g, int(strategy.atr_len))
                                    for g in _contract_segments(frames[p])])
        ok, fails = run_checks(pv.trades, pv.equity, starting_cash,
                               float(strategy.target_pts),
                               float(strategy.stop_pts), None,
                               c.slippage, f, verbose=False,
                               stop_managed=bool(strategy.ber_k) or bool(strategy.be_trigger_pts
                                                 or strategy.trail_pts
                                                 or strategy.struct_trail
                                                 or strategy.step_trail_pts
                                                 or strategy.lock_ladder
                                                 or strategy.close_be[0]
                                                 or strategy.close_be[2]
                                                 or strategy.ha_stop_rr
                                                 or strategy.runner
                                                 or strategy.candle_stop[0]
                                                 or strategy.or_stop[0]
                                                 or strategy.stop_entry[0]
                                                 or strategy.fvg_levels[0] or strategy.nt8_stop[0] or strategy.pb1[0] or strategy.pb1_half or strategy.lsx[0] or strategy.imp[0]),
                               target_free=bool(strategy.ha_stop_rr) or bool(strategy.or_stop[0]) or bool(strategy.stop_entry[0])
                                           or bool(strategy.fvg_levels[0]) or bool(strategy.pb1[0]) or bool(strategy.lsx[0]) or bool(strategy.imp[0]) or (len(strategy.candle_stop) > 2
                                                                         and strategy.candle_stop[2] > 0),
                               stop_scale=scale,
                               tick_size=strategy.tick_size,
                               target2_pts=float(strategy.target2_pts),
                               roll_ends=segment_ends(frames[p]), flat_at=int(strategy.flat_at),
                               stop_entry_bars=max(int(strategy.stop_entry[1]), int(strategy.limit_entry), int(strategy.pb1[3]) if strategy.pb1[4] == 1 else 0, int(strategy.imp[0])))
        views[p] = pv
        if not ok:
            failures[p] = fails
    return views, failures


def run(strategy, open_holdout=None, hypothesis=None, ledger_path=None,
        data_path=DATA_PATH, starting_cash=STARTING_CASH, verbose=True,
        df=None, frames=None):
    """Run `strategy` and return a `Result` holding IS -- and only IS, unless
    a holdout was explicitly opened.

    All three periods are simulated: CONSTITUTION R13 leaves no way to ask for
    fewer, and that is the point of the rule. What this function controls is
    what comes BACK. Views are built for IS and for an opened holdout; the
    other periods' numbers are dropped before this function returns, so there
    is no attribute, no flag and no dictionary key that produces them.

    `df` / `frames` let a caller that already has the series in memory reuse it
    -- the grid loads a 400k-row parquet once rather than 504 times. They are a
    performance argument only: passing them cannot change what is computed, and
    cannot widen what comes back.
    """
    if not isinstance(strategy, Strategy):
        raise TypeError(
            f"run() takes a Strategy, got {type(strategy).__name__}. The point "
            f"of the object is that a run is described in one place.")

    holdout = _validate_holdout_request(open_holdout, hypothesis)

    if df is None:
        df = load_raw(data_path, source_tz='UTC', keep_contract=True)
    if frames is None:
        frames = split(df)

    bt = simulate(strategy, df, starting_cash=starting_cash, hypothesis=hypothesis)

    # The ledger entry is written BEFORE the numbers are handed over. If the
    # write fails -- because this hypothesis already spent this window -- the
    # caller gets the error instead of the result, which is the only ordering
    # that makes clause 4 mean anything.
    opened = ()
    if holdout is not None:
        write_ledger_entry(hypothesis, holdout, ledger_path=ledger_path)
        opened = (holdout,)

    accessible = ('IS',) + opened
    views, failures = assemble(strategy, bt, frames, accessible,
                               starting_cash=starting_cash)
    if failures:
        p = sorted(failures)[0]
        fails = failures[p]
        which = sorted({x.split(' FAIL')[0] for x in fails})
        raise CheckFailure(
            f"{strategy.name}: {p} failed {', '.join(which)} "
            f"({len(fails)} failure(s)). First: {fails[0]}")

    # Everything not in `accessible` goes out of scope here, unreferenced.
    result = Result(views, strategy, bt.manifest, opened=opened)

    if verbose:
        print(summary(result))
    return result


def summary(result):
    """The short text a run prints. Whatever the Result holds, and no more."""
    s = result.strategy
    out = []
    out.append('=' * 74)
    out.append(s.describe())
    out.append('=' * 74)
    out.append(f"periods_hash {result.manifest['spec_11_periods_hash']}  "
               f"data_hash {result.manifest['data_hash']}")
    if result.opened:
        out.append(f"HOLDOUT OPENED: {', '.join(result.opened)}  "
                   f"hypothesis {result.manifest.get('hypothesis')!r}  "
                   f"(SPEC 11 clause 4 -- spent, once)")
    out.append('')
    hdr = (f"{'':<6}{'trades':>8}{'win%':>8}{'net P&L':>13}{'expectancy':>12}"
           f"{'max DD':>11}{'R2':>9}{'consecL':>9}{'ties':>7}")
    out.append(hdr)
    out.append('-' * len(hdr))
    for p, v in result.items():
        out.append(f"{p:<6}{v.n_trades:>8}{v.win_rate:>8.1f}"
                   f"{v.net_pnl:>13,.2f}{v.expectancy:>12,.2f}"
                   f"{v.max_dd_dollars:>11,.0f}{v.equity_r2:>9.4f}"
                   f"{v.max_consec_losses:>9}{v.tie_count:>7}")
    out.append('')
    out.append('[PASS] all 9 checks, every period above')

    hidden = [p for p in PERIOD_NAMES if p not in result.periods]
    if hidden:
        out.append(f"{', '.join(hidden)} not opened -- reading r.{hidden[0]} raises.")
    out.append('IS is NOT A RESULT (CONSTITUTION R5): it is where the '
               'hypothesis was formed.')
    return '\n'.join(out)
