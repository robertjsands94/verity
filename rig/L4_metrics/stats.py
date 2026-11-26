"""Concentration and fragility metrics.

These answer one question: does the config still work once its luckiest trades,
or its luckiest days, are taken away? A config that only clears zero with its
top 5 trades is not a strategy, so these belong in the leaderboard next to net
P&L, not in a footnote.

Note on event bars: `event_bars()` is deliberately independent of the L1
validation card. The card finds DATA DEFECTS; this finds REAL MARKET EVENTS.
Wiring one to the other means every tightening of data QC silently blinds the
event-dependence metric. The card's flagged set drives the taint gate, nothing else.
"""
import numpy as np
import pandas as pd

TARGET_EXIT, STOP_EXIT, SESSION_EXIT = 1, 2, 3


def event_bars(df, bar_minutes=1, n_sigma=10):
    """Bars carrying an outsized within-session return.

    Sigma is computed on returns inside continuous session segments only: the
    first bar after any gap is dropped, so a move across a halt is never
    mistaken for a one-bar return.
    """
    expected = pd.Timedelta(minutes=bar_minutes)
    contiguous = df.index.to_series().diff() == expected
    returns = df['close'].pct_change()[contiguous].dropna()
    sigma = returns.std()
    return returns[returns.abs() > n_sigma * sigma].index


def tie_positions(trades, high, low, tick):
    """Trades closed by SPEC 5's same-bar stop-wins rule.

    A tie is a bar on which the stop AND the target were both touched. SPEC 5
    resolves it to the stop. Whether that is what actually happened depends on
    the intrabar price path, which 1-minute OHLC cannot show and which no data
    in this repo can settle (data/tick data/ is empty). So a tie-resolved trade
    is an ASSUMPTION, not a measurement, and a config whose edge leans on ties
    is leaning on that assumption.

    "Touched" is the engine's own test: the stop at or beyond its level, the
    target one tick through it (SPEC 4a), on every bar including the entry
    bar (SPEC 3, A30).
    """
    # Over whole arrays: the same per-trade test, every trade at once.
    if len(trades) == 0:
        return []
    x = np.asarray(trades['exit_idx'], dtype=np.int64)
    hi, lo = high[x], low[x]
    stop, tgt = trades['stop_price'], trades['target_price']
    both = np.where(trades['direction'] == 1,
                    (lo <= stop) & (hi >= tgt + tick),
                    (hi >= stop) & (lo <= tgt - tick))
    # A55: a tie is decided by NT8's bar path and may exit either way.
    return np.nonzero(np.isin(trades['exit_reason'], (1, STOP_EXIT)) & both)[0].tolist()


def _equity(trades, n_bars, starting_cash, drop=None):
    pnl_per_bar = np.zeros(n_bars)
    if len(trades):
        keep = np.ones(len(trades), dtype=bool)
        if drop:
            keep[list(drop)] = False
        # add.at is unbuffered and runs in trade order: the same additions,
        # in the same order, as the per-trade loop it replaces.
        np.add.at(pnl_per_bar, np.asarray(trades['exit_idx'], dtype=np.int64)[keep],
                  np.asarray(trades['pnl_dollars'], dtype=np.float64)[keep])
    return starting_cash + np.cumsum(pnl_per_bar)


def ols_r2(y):
    """R^2 of a straight-line fit of y on bar number; None if y is flat.

    Closed form, Sxy^2 / (Sxx * Syy) on centred data, instead of polyfit: the
    same quantity (within 2e-14 on real curves), 25x faster, and better
    conditioned than a least-squares solve against x up to ~500k. The one
    implementation; callers choose what a flat curve reports.
    """
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    x = np.arange(n) - (n - 1) / 2.0
    yc = y - y.mean()
    syy = float(yc @ yc)
    if syy == 0:
        return None
    sxy = float(x @ yc)
    return sxy * sxy / (float(x @ x) * syy)


def _r_squared(equity):
    r = ols_r2(equity)
    return 0.0 if r is None else r


def _longest_flat(equity):
    """Max bars between equity highs."""
    running_max = np.maximum.accumulate(equity)
    at_high = np.flatnonzero(equity >= running_max)
    if len(at_high) == 0:
        return len(equity)
    spans = np.diff(at_high, prepend=0)
    return int(max(spans.max(), len(equity) - 1 - at_high[-1]))


def _loss_streaks(pnl):
    """Lengths of every consecutive-loss run."""
    streaks, run = [], 0
    for p in pnl:
        if p <= 0:
            run += 1
        else:
            if run: streaks.append(run)
            run = 0
    if run: streaks.append(run)
    return np.array(streaks) if streaks else np.array([0])


def concentration_metrics(trades, n_bars, starting_cash, target_pts, point_value,
                          event_positions=None, tie_inputs=None):
    """Fragility metrics for one config.

    event_positions: bar indices of event bars (see event_bars), NOT the
    validation card's flagged set.
    """
    pnl = np.asarray(trades['pnl_dollars'], dtype=float)
    n = len(pnl)
    net = float(pnl.sum())

    order = np.argsort(-pnl)
    winners = order[pnl[order] > 0]
    top5 = winners[:5]
    top5_pnl = float(pnl[top5].sum())

    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(abs(losses.mean())) if len(losses) else 0.0
    denom = avg_win + avg_loss
    breakeven_wins = n * (avg_loss / denom) if denom else float('nan')

    if event_positions and n:
        # A trade touches an event bar if any bar in [entry, exit] is one.
        # A prefix count over the bars answers that per trade in one step,
        # where the loop walked every bar of every trade.
        e = np.asarray(trades['entry_idx'], dtype=np.int64)
        x = np.asarray(trades['exit_idx'], dtype=np.int64)
        size = int(max(x.max(), e.max())) + 1
        ep = np.fromiter(event_positions, dtype=np.int64)
        is_event = np.zeros(size, dtype=np.int64)
        is_event[ep[(ep >= 0) & (ep < size)]] = 1
        cum = np.concatenate([[0], np.cumsum(is_event)])
        hit = (x >= e) & (cum[np.maximum(x, e) + 1] - cum[e] > 0)
        touched = np.nonzero(hit)[0].tolist()
    else:
        touched = []
    event_pnl = float(pnl[touched].sum()) if touched else 0.0

    reason = np.asarray(trades['exit_reason'])
    sess = reason == SESSION_EXIT

    if tie_inputs is not None:
        ties = tie_positions(trades, *tie_inputs)   # (high, low, tick)
    else:
        ties = []
    tie_pnl = float(pnl[ties].sum()) if ties else 0.0

    streaks = _loss_streaks(pnl)
    eq_full = _equity(trades, n_bars, starting_cash)
    eq_ex5 = _equity(trades, n_bars, starting_cash, drop=set(top5.tolist()))

    return {
        'pnl_ex_top5':              net - top5_pnl,
        # TP 0 means NO TARGET (the 'signal' exit mode closes the position on
        # the next opposite cross). "P&L in units of the target" is then not a
        # small number or a zero -- it is undefined, the same way
        # event_pnl_share is undefined at zero net. Reporting NaN says that;
        # dividing crashed a sweep 1.03 h into stage 2.
        'net_pnl_in_target_units':  (net / (target_pts * point_value)
                                     if target_pts else float('nan')),
        'win_count_margin':         len(wins) - breakeven_wins,
        'loss_streak_p95':          float(np.percentile(streaks, 95)),
        'max_consec_losses':        int(streaks.max()),
        'session_exit_share':       float(sess.mean()),
        'mean_pnl_session':         float(pnl[sess].mean()) if sess.any() else float('nan'),
        'mean_pnl_stop':            float(pnl[reason == STOP_EXIT].mean()) if (reason == STOP_EXIT).any() else float('nan'),
        'mean_pnl_target':          float(pnl[reason == TARGET_EXIT].mean()) if (reason == TARGET_EXIT).any() else float('nan'),
        'event_pnl_share':          event_pnl / net if net else float('nan'),
        'tie_count':                len(ties),
        'tie_pnl_share':            tie_pnl / net if net else float('nan'),
        'longest_flat':             _longest_flat(eq_full),
        'r2_ex_top5':               _r_squared(eq_ex5),
        # context, not leaderboard columns
        '_net_pnl': net, '_n_trades': n, '_n_wins': len(wins),
        '_breakeven_wins': breakeven_wins, '_n_touched': len(touched),
        '_n_session': int(sess.sum()), '_r2_full': _r_squared(eq_full),
        '_tie_pnl': tie_pnl,
    }


COLUMNS = ['pnl_ex_top5', 'net_pnl_in_target_units', 'win_count_margin',
           'loss_streak_p95', 'max_consec_losses', 'session_exit_share',
           'mean_pnl_session', 'mean_pnl_stop', 'mean_pnl_target',
           'event_pnl_share', 'tie_count', 'tie_pnl_share',
           'longest_flat', 'r2_ex_top5']


def format_block(m):
    return "\n".join([
        f"  pnl_ex_top5              ${m['pnl_ex_top5']:>12,.2f}   (net ${m['_net_pnl']:,.2f} less top 5 winners)",
        f"  net_pnl_in_target_units   {m['net_pnl_in_target_units']:>12.2f}   target hits the whole edge is worth",
        f"  win_count_margin          {m['win_count_margin']:>12.2f}   ({m['_n_wins']} wins vs {m['_breakeven_wins']:.1f} needed to break even)",
        f"  loss_streak_p95           {m['loss_streak_p95']:>12.1f}   consecutive losses",
        f"  max_consec_losses         {m['max_consec_losses']:>12,d}   consecutive losses",
        f"  session_exit_share        {m['session_exit_share']:>12.2%}   ({m['_n_session']} of {m['_n_trades']} trades)",
        f"    mean P&L  session      ${m['mean_pnl_session']:>12,.2f}",
        f"    mean P&L  stop         ${m['mean_pnl_stop']:>12,.2f}",
        f"    mean P&L  target       ${m['mean_pnl_target']:>12,.2f}",
        f"  event_pnl_share           {m['event_pnl_share']:>12.2%}   ({m['_n_touched']} trades touch a >10-sigma event bar)",
        f"  tie_count                 {m['tie_count']:>12,d}   trades resolved by the SPEC 5 stop-wins rule",
        f"  tie_pnl_share             {m['tie_pnl_share']:>12.2%}   (${m['_tie_pnl']:,.2f} of net) - UNVERIFIABLE without tick data",
        f"  longest_flat              {m['longest_flat']:>12,d}   bars between equity highs",
        f"  r2_ex_top5                {m['r2_ex_top5']:>12.4f}   (full-curve r2 {m['_r2_full']:.4f})",
    ])
