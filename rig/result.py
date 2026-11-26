"""The result object: metrics as attributes, and the holdout kept shut.

Two jobs.

**Packaging.** `PeriodView` puts everything `L4_metrics/stats.py` already
computes onto one object, so a script asks `r.IS.equity_r2` instead of knowing
a parquet column name and a file path. The hour, session and weekday buckets
that used to need a second pass over the grid (`aggregate_hours.py`, now
deleted) fall out of the same assembly: the trades are right here, with their
timestamps, which is the only thing that script was ever missing.

**Refusal.** A `Result` contains views only for the periods the caller was
entitled to see. An IS-only run does not hold OOS1 and OOS2 numbers behind a
flag -- it does not hold them at all; they are computed inside run_backtest,
because CONSTITUTION R13 leaves no way not to, and then dropped on the floor.
`r.OOS1` raises. This is the one thing in the front door that is deliberately
NOT convenient.
"""

import numpy as np
import pandas as pd

from rig.L4_metrics.stats import concentration_metrics, event_bars
from rig.periods import PERIOD_NAMES, PeriodError

STARTING_CASH = 100000.0

# Sessions in America/New_York local time, which is what these names mean.
# Lifted verbatim from the deleted aggregate_hours.py. ASIA wraps midnight and
# is handled as such. Since SPEC 12.1 entries run in every hour the exchange
# is open, so every session can hold trades (SPEC 7's 13:00-21:00 UTC window,
# which left ASIA empty by construction, is retired).
SESSIONS = [
    ('ASIA',     18 * 60, 3 * 60),            # 18:00 -> 03:00, wraps midnight
    ('LONDON',   3 * 60, 9 * 60 + 30),
    ('NY_AM',    9 * 60 + 30, 12 * 60),
    ('NY_LUNCH', 12 * 60, 13 * 60 + 30),
    ('NY_PM',    13 * 60 + 30, 16 * 60),
    ('AFTER',    16 * 60, 18 * 60),
]

WEEKDAYS = ('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun')


# session_of() tabulated once over the minutes of a day, so a trade's session
# is a lookup. Built FROM session_of, so the two cannot disagree.
_SESSION_NAMES = [k for k, _, _ in SESSIONS]


class HoldoutNotOpenedError(PeriodError):
    """Raised when a run's caller reaches for a holdout it did not open.

    SPEC 11 clause 4 makes OOS1 and OOS2 single-use per hypothesis. A number
    you can read by accident is not single-use, so this is a hard error and
    not an empty value: there is nothing to return that would be honest.
    """


def session_of(minute_of_day):
    for name, a, b in SESSIONS:
        if a < b:
            if a <= minute_of_day < b:
                return name
        elif minute_of_day >= a or minute_of_day < b:   # wraps midnight
            return name
    return 'AFTER'


_SESSION_CODE = np.array([_SESSION_NAMES.index(session_of(m))
                          for m in range(24 * 60)], dtype=np.int64)


def _drawdown(equity):
    running_max = np.maximum.accumulate(equity)
    dd = equity - running_max
    return float(abs(dd.min())), float(abs((dd / running_max).min()) * 100)


def _intratrade_drawdown(trades, equity, high, low, point_value):
    """Max drawdown of closed equity marked, on every bar a trade is held,
    to that bar's ADVERSE extreme (low for a long, high for a short).

    The companion to `_drawdown`, not a replacement: closed-trade equity only
    moves on exit bars and cannot see how far a trade went against it first.
    Held bars are [entry, exit) -- the exit bar's loss is already booked in
    `equity`. Gross of costs, which are booked at the exit. Each scale-out leg
    is its own row and is marked on its own.
    """
    if len(trades) == 0:
        return _drawdown(equity)[0]
    e = np.asarray(trades['entry_idx'], dtype=np.int64)
    x = np.asarray(trades['exit_idx'], dtype=np.int64)
    n_held = x - e
    rows = np.repeat(np.arange(len(e)), n_held)
    bars = np.repeat(e, n_held) + (np.arange(n_held.sum())
                                   - np.repeat(np.cumsum(n_held) - n_held, n_held))
    d = np.asarray(trades['direction'], dtype=np.float64)[rows]
    ep = np.asarray(trades['entry_price'], dtype=np.float64)[rows]
    worst = np.where(d == 1, low[bars] - ep, ep - high[bars])
    mark = np.zeros(len(equity))
    np.add.at(mark, bars, np.minimum(worst, 0.0) * point_value)
    eq = equity + mark
    return float((np.maximum.accumulate(eq) - eq).max())


# One New-York-converted copy of each period's index, reused by every variant.
# tz_convert on a 117k-bar index was ~19% of the cost of measuring a variant,
# and it is a property of the PERIOD, not of the config -- the same three
# indexes are converted over and over in a sweep. Keyed on the index's own
# endpoints and length, so a different frame cannot collide with a cached one.
_NY_CACHE = {}


def _ny(index):
    """(hour, minute-of-day, weekday) of each bar in New York, per period.

    The arrays, not the converted index, are cached: reading `.hour` off a
    cached index still ran the timezone arithmetic on every call.
    """
    key = (index[0], index[-1], len(index))
    hit = _NY_CACHE.get(key)
    if hit is None:
        ny = index.tz_convert('America/New_York')
        hit = (ny.hour.values, (ny.hour * 60 + ny.minute).values,
               ny.dayofweek.values)
        _NY_CACHE[key] = hit
    return hit


def _buckets(trades, index):
    """Realised P&L by entry hour, session and weekday.

    Attribution is by ENTRY time -- "when I took the trade", which is the
    question a session breakdown is asked to answer.

    Times are **America/New_York**, not UTC. The rig defines its windows in UTC
    (SPEC 7, and the SPEC 11 boundaries) but a session breakdown is a statement
    about the New York trading day. `tz_convert` handles the EST/EDT switch,
    which a fixed offset would get wrong for half the year.
    """
    hour_pnl, hour_n = [0.0] * 24, [0] * 24
    sess_pnl = {k: 0.0 for k, _, _ in SESSIONS}
    sess_n = {k: 0 for k, _, _ in SESSIONS}
    wd_pnl = {k: 0.0 for k in WEEKDAYS}
    wd_n = {k: 0 for k in WEEKDAYS}

    if len(trades):
        hour, minute, weekday = _ny(index)
        ei = trades['entry_idx'].astype(int)
        pnl = np.asarray(trades['pnl_dollars'], dtype=np.float64)
        # bincount adds each weight to its bin in trade order -- the same sums,
        # in the same order, as the per-trade loop it replaces.
        def _sum(codes, n):
            return (np.bincount(codes, weights=pnl, minlength=n).tolist(),
                    np.bincount(codes, minlength=n).tolist())
        hour_pnl, hour_n = _sum(hour[ei], 24)
        sp, sn = _sum(_SESSION_CODE[minute[ei]], len(_SESSION_NAMES))
        wp, wn = _sum(weekday[ei], 7)
        for i, k in enumerate(_SESSION_NAMES):
            sess_pnl[k] += sp[i]
            sess_n[k] += sn[i]
        for i, k in enumerate(WEEKDAYS):
            wd_pnl[k] += wp[i]
            wd_n[k] += wn[i]

    return {
        'hour_pnl': [round(v, 2) for v in hour_pnl], 'hour_n': hour_n,
        'session_pnl': {k: round(v, 2) for k, v in sess_pnl.items()},
        'session_n': sess_n,
        'weekday_pnl': {k: round(v, 2) for k, v in wd_pnl.items()},
        'weekday_n': wd_n,
    }


class PeriodView:
    """One period's trades, equity and every metric already computed for it.

    Everything in `L4_metrics.stats.concentration_metrics` is here as an
    attribute, alongside the ordinary accounting. Nothing is recomputed on
    access; it is all assembled once, when the run finishes.
    """

    def __init__(self, pr, frame, strategy, starting_cash=STARTING_CASH,
                 event_positions=None):
        self.period = pr.period
        self.trades = pr.trades
        self.equity = pr.equity
        self.bars = pr.bars
        self.index = pr.index
        self.open_trade = pr.open_trade
        self.start = frame.index[0]
        self.end = frame.index[-1]
        self.starting_cash = starting_cash

        pnl = self.trades['pnl_dollars'].astype(float)
        wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
        gross_profit, gross_loss = float(wins.sum()), float(abs(losses.sum()))

        self.n_trades = int(len(self.trades))
        self.wins = int(len(wins))
        self.losses = int(len(losses))
        self.net_pnl = float(pnl.sum())
        self.win_rate = float((pnl > 0).mean() * 100) if len(pnl) else float('nan')
        self.avg_win = float(wins.mean()) if len(wins) else 0.0
        self.avg_loss = float(losses.mean()) if len(losses) else 0.0
        self.expectancy = float(pnl.mean()) if len(pnl) else float('nan')
        self.gross_profit = gross_profit
        self.gross_loss = gross_loss
        self.profit_factor = (gross_profit / gross_loss if gross_loss
                              else float('inf'))
        self.max_dd_dollars, self.max_dd_pct = _drawdown(self.equity)
        self.max_dd_intratrade = _intratrade_drawdown(
            self.trades, self.equity, frame['high'].values, frame['low'].values,
            strategy.point_value)

        # --- friction, decomposed exactly (not estimated) -------------------
        #
        # net_pnl is what the rig reports and always has been. These break it
        # into what the market gave and what the broker took, so a strategy
        # that only survives without costs is visible as such rather than
        # having to be inferred by re-running under the `zero` profile.
        #
        #   commission_paid  commission x number of trades
        #   slippage_paid    slippage x point_value x sides ACTUALLY paid.
        #                    Entry always pays. The exit pays only on a stop
        #                    or a session exit -- both market orders. A target
        #                    exit pays nothing: it is a limit order that fills
        #                    at its price or not at all.
        #   raw_pnl          net + commission + slippage: what THESE trades
        #                    would have returned frictionless.
        #
        # raw_pnl is NOT what the `zero` cost profile produces. Slippage moves
        # the entry fill, which moves the stop level, which can change which
        # bar exits and therefore which later signals become trades (SPEC 6).
        # `zero` is a different simulation with a different trade list; this is
        # a decomposition of THIS one. Both are useful and they are not the
        # same number.
        c = strategy.resolved_costs
        n = len(self.trades)
        self.commission_paid = float(c.commission * n)
        if n:
            pays_exit = np.isin(self.trades['exit_reason'], (2, 3))
            sides = 1 + pays_exit.astype(float)
            self.slippage_paid = float(
                (c.slippage * strategy.point_value * sides).sum())
        else:
            self.slippage_paid = 0.0
        self.fees_paid = self.commission_paid + self.slippage_paid
        self.raw_pnl = self.net_pnl + self.fees_paid
        self.fee_share = (self.fees_paid / self.raw_pnl
                          if self.raw_pnl > 0 else float('nan'))

        reason = self.trades['exit_reason']
        self.stop_count = int((reason == 2).sum())
        self.target_count = int((reason == 1).sum())
        self.session_count = int((reason == 3).sum())

        # SPEC 5 diagnostic, off the engine. Nothing branches on it.
        self.tie_count = int(pr.tie_count)

        # event_bars is a property of the PERIOD, not of the config: it scans
        # the frame's returns and knows nothing about trades. Computing it here
        # is correct but wasteful when many configs share a frame, so a caller
        # sweeping a grid may pass it in. Same set either way -- this is a
        # cache, not a variant.
        if event_positions is None:
            # get_indexer is vectorised; the dict comprehension this replaces
            # iterated every bar timestamp in Python and was 65% of the cost of
            # assembling a result. -1 marks a timestamp not in the frame, which
            # cannot happen here but is filtered rather than assumed.
            loc = frame.index.get_indexer(event_bars(frame))
            event_positions = set(loc[loc >= 0].tolist())
        m = concentration_metrics(self.trades, self.bars, starting_cash,
                                  strategy.target_pts, strategy.point_value,
                                  event_positions,
                                  (frame['high'].values, frame['low'].values,
                                   float(strategy.tick_size)))
        self.metrics = m
        self.equity_r2 = m['_r2_full']
        self.r2_ex_top5 = m['r2_ex_top5']
        self.pnl_ex_top5 = m['pnl_ex_top5']
        self.net_pnl_in_target_units = m['net_pnl_in_target_units']
        self.win_count_margin = m['win_count_margin']
        self.loss_streak_p95 = m['loss_streak_p95']
        self.max_consec_losses = m['max_consec_losses']
        self.session_exit_share = m['session_exit_share']
        self.mean_pnl_session = m['mean_pnl_session']
        self.mean_pnl_stop = m['mean_pnl_stop']
        self.mean_pnl_target = m['mean_pnl_target']
        self.event_pnl_share = m['event_pnl_share']
        self.tie_pnl_share = m['tie_pnl_share']
        self.longest_flat = m['longest_flat']

        b = _buckets(self.trades, frame.index)
        self.hour_pnl = b['hour_pnl']
        self.hour_n = b['hour_n']
        self.session_pnl = b['session_pnl']
        self.session_n = b['session_n']
        self.weekday_pnl = b['weekday_pnl']
        self.weekday_n = b['weekday_n']

    def row(self):
        """The flat record this period contributes to `Result.to_parquet`."""
        return {
            'period': self.period,
            'period_start': str(self.start), 'period_end': str(self.end),
            'bars': self.bars,
            'trades': self.n_trades, 'wins': self.wins,
            'win_rate': self.win_rate,
            'avg_win': self.avg_win, 'avg_loss': self.avg_loss,
            'raw_pnl': self.raw_pnl, 'fees_paid': self.fees_paid,
            'commission_paid': self.commission_paid,
            'slippage_paid': self.slippage_paid,
            'fee_share': self.fee_share,
            'net_pnl': self.net_pnl, 'expectancy': self.expectancy,
            'profit_factor': self.profit_factor,
            'max_dd_dollars': self.max_dd_dollars, 'max_dd_pct': self.max_dd_pct,
            'max_dd_intratrade': self.max_dd_intratrade,
            'equity_r2': self.equity_r2, 'r2_ex_top5': self.r2_ex_top5,
            'pnl_ex_top5': self.pnl_ex_top5,
            'net_pnl_in_target_units': self.net_pnl_in_target_units,
            'win_count_margin': self.win_count_margin,
            'loss_streak_p95': self.loss_streak_p95,
            'max_consec_losses': self.max_consec_losses,
            'session_exit_share': self.session_exit_share,
            'session_exit_mean_pnl': self.mean_pnl_session,
            'stop_count': self.stop_count, 'target_count': self.target_count,
            'session_count': self.session_count,
            'event_pnl_share': self.event_pnl_share,
            'engine_tie_count': self.tie_count,
            'tie_pnl_share': self.tie_pnl_share,
            'longest_flat': self.longest_flat,
        }

    def __repr__(self):
        return (f"<PeriodView {self.period} {self.n_trades} trades "
                f"net ${self.net_pnl:,.2f} r2 {self.equity_r2:.4f}>")


class Result:
    """The periods this run was entitled to report.

    `IS` is always present. A holdout attribute exists only if the run opened
    that holdout through the ledger; otherwise reaching for it raises. The
    numbers are not hidden behind the attribute -- they were never put in the
    object.
    """

    def __init__(self, views, strategy, manifest, opened=()):
        self._views = dict(views)
        self.strategy = strategy
        self.manifest = manifest
        self.opened = tuple(opened)

    # --- access ------------------------------------------------------------

    def __getitem__(self, period):
        if period not in PERIOD_NAMES:
            raise PeriodError(f"{period!r} is not a declared period")
        if period not in self._views:
            raise HoldoutNotOpenedError(self._refusal(period))
        return self._views[period]

    def _refusal(self, period):
        return (
            f"{period} was not opened by this run, so this Result does not "
            f"contain it. SPEC 11 clause 4: a holdout is single-use per "
            f"hypothesis and opening one is an explicit, ledgered act. To "
            f"spend it:\n"
            f"    run(strategy, open_holdout={period!r}, hypothesis='...')\n"
            f"There is no flag that makes this attribute appear on an IS run.")

    @property
    def IS(self):
        return self['IS']

    @property
    def OOS1(self):
        return self['OOS1']

    @property
    def OOS2(self):
        return self['OOS2']

    @property
    def periods(self):
        """The period names this Result actually holds, in time order."""
        return tuple(p for p in PERIOD_NAMES if p in self._views)

    def items(self):
        return [(p, self._views[p]) for p in self.periods]

    def blended(self, *a, **k):
        """Refused on purpose, exactly as BacktestResult refuses it."""
        raise PeriodError(
            "a blended IS+OOS1+OOS2 total is not a reportable quantity "
            "(SPEC 11 clause 3). Report the periods separately.")

    # --- persistence -------------------------------------------------------

    def to_parquet(self, path):
        """One row per period held, plus the run's identity on every row.

        A period this run did not open contributes no row. The file therefore
        cannot be read back into a holdout number that was never looked at.
        """
        s = self.strategy
        c = s.resolved_costs
        rows = []
        for p in self.periods:
            rows.append({
                'strategy': s.name, 'instrument': s.instrument,
                'stop_pts': float(s.stop_pts), 'target_pts': float(s.target_pts),
                'rr': float(s.target_pts) / float(s.stop_pts),
                'commission': c.commission, 'slippage': c.slippage,
                **self._views[p].row(),
                'periods_hash': self.manifest['spec_11_periods_hash'],
                'data_hash': self.manifest['data_hash'],
                'hypothesis': self.manifest.get('hypothesis'),
                'holdouts_opened': ','.join(self.opened),
                'result_label': (
                    'NOT A RESULT (in-sample, CONSTITUTION R5)' if p == 'IS'
                    else f'HOLDOUT {p} (SPEC 11, single-use)'),
            })
        out = pd.DataFrame(rows)
        out.to_parquet(path, index=False)
        return out

    def __repr__(self):
        return (f"<Result {self.strategy.name} periods={list(self.periods)}>")
