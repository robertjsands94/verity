"""BACKTEST ENGINE TRUTH SUITE -- the cases.

Tiny synthetic markets whose right answer is obvious on paper. Every expected
value is a LITERAL. Nothing here recomputes a stop, a target or a P&L; it
only states what the answer is. Bars are (open, high, low, close). The
engine is driven through its production entry point, run_backtest.

Engine facts these literals rest on (SPEC.md): entry at the NEXT bar's open
+/- slippage (2); the entry bar is read by its high/low (3); a target fills
at its limit only one tick THROUGH it (4a); a bar reaching both stop and
target fills whichever side NT8's fill order reaches first (5, A55); a stop gapped past fills at the open (9a); one trade
row = one contract -- there is no quantity setting, two contracts exist only
as the two legs of a scale-out (A18).
"""
import numpy as np
import pandas as pd

from rig.engine.backtest import run_backtest
from rig.periods import PERIOD_BOUNDS

PV, TICK = 20.0, 0.25
T0 = pd.Timestamp(PERIOD_BOUNDS['OOS1'][0], tz='UTC') + pd.Timedelta(days=2, hours=14)  # Mon: OOS1 opens on a Saturday (A54)
F = (100.0, 100.0, 100.0, 100.0)


class TruthFailure(AssertionError):
    def __init__(self, expected, actual, bar=None, trade=None, reason=''):
        self.expected, self.actual, self.bar, self.trade, self.reason = \
            expected, actual, bar, trade, reason
        super().__init__(f"{reason}: expected {expected!r}, got {actual!r}")


def run(bars, signals, sl, tp, comm=0.0, slip=0.0, signal_fn=None, **kw):
    idx = pd.date_range(T0, periods=len(bars), freq='1min')
    hand = pd.DataFrame(np.array(bars, float), index=idx,
                        columns=['open', 'high', 'low', 'close'])
    hand['signal'] = signals

    def pad(p):
        a = pd.Timestamp(PERIOD_BOUNDS[p][0], tz='UTC') + pd.Timedelta(hours=13)
        return pd.DataFrame({'open': 100.0, 'high': 100.0, 'low': 100.0,
                             'close': 100.0, 'signal': 0},
                            index=pd.date_range(a, periods=3, freq='1min'))

    df = pd.concat([pad('IS'), hand, pad('OOS2')]).sort_index()
    fn = signal_fn or (lambda g: g['signal'].values.astype(np.int8))
    return run_backtest(df, fn, float(sl), float(tp), PV, comm, slip,
                        tick_size=TICK, **kw)['OOS1'], hand


def check(expected, actual, reason, bar=None, trade=None):
    if expected != actual:
        raise TruthFailure(expected, actual, bar, trade, reason)


def one(res, n=1):
    check(n, len(res.trades), 'number of closed trade rows')
    return res.trades[0]


def _t(t):
    return {k: t[k].item() for k in t.dtype.names}


# 1, 2 -------------------------------------------------------------------------
def long_entry():
    res, h = run([F, (100, 101, 99, 100.5)], [1, 0], sl=10, tp=10, slip=0.25)
    sig, ent, px, d, _ = res.open_trade
    check(0, sig, 'signal bar'); check(1, ent, 'entry bar')
    check(T0 + pd.Timedelta(minutes=1), h.index[ent], 'entry time')
    check(100.25, px, 'fill = open 100 + slippage 0.25'); check(1, d, 'direction')
    check(0, len(res.trades), 'quantity: one open position, no closed rows')


def short_entry():
    res, h = run([F, (100, 101, 99, 100.5)], [-1, 0], sl=10, tp=10, slip=0.25)
    sig, ent, px, d, _ = res.open_trade
    check(0, sig, 'signal bar'); check(1, ent, 'entry bar')
    check(T0 + pd.Timedelta(minutes=1), h.index[ent], 'entry time')
    check(99.75, px, 'fill = open 100 - slippage 0.25'); check(-1, d, 'direction')
    check(0, len(res.trades), 'quantity: one open position, no closed rows')


# 3-6: entry 100, stop 5, target 10, no costs ------------------------------------
def _exit(bars, d, price, reason_code, idx=2):
    res, h = run(bars, [d, 0, 0], sl=5, tp=10)
    t = one(res)
    for exp, act, why in ((idx, t['exit_idx'], 'exit bar'),
                          (reason_code, t['exit_reason'], 'exit reason (1 target, 2 stop)'),
                          (price, t['exit_price'], 'exit price')):
        check(exp, act.item(), why, bar=tuple(bars[idx]), trade=_t(t))


def long_target():  _exit([F, F, (101, 111, 100, 110)], 1, 110.0, 1)
def long_stop():    _exit([F, F, (100, 101, 94, 96)], 1, 95.0, 2)
def short_target(): _exit([F, F, (99, 100, 89, 90)], -1, 90.0, 1)
def short_stop():   _exit([F, F, (100, 106, 99, 104)], -1, 105.0, 2)


# SPEC 3 (A30): the fill is at the entry bar's OPEN, so its low of 94 came
# after the fill -- a stop on the ENTRY bar. The old optimistic rule read only
# the close (100) and let this trade live; this case exists to catch that.
def stop_on_entry_bar():
    _exit([F, (100, 101, 94, 100), F], 1, 95.0, 2, idx=1)


# 7. SPEC 9a: a bar OPENING below a long stop fills at that open, not the stop.
def gap_through_stop():
    _exit([F, F, (90, 91, 88, 90)], 1, 90.0, 2)


# 8. SPEC 5 (A55): stop 95 and target 110 both inside the bar. The low is nearer
# the open (6 vs 11), so NT8's order reaches the stop first -> STOP, at 95.
def stop_and_target_same_bar():
    _exit([F, F, (100, 111, 94, 100)], 1, 95.0, 2)


# 9. The decision at bar N cannot see bar N+1. Production path: a real
# strategy (EMA 2/3 cross) through run_backtest. Bar N=10 closes 105 -> cross
# up. Bar N+1 is then made absurd (collapse to 1); its OPEN is the fill and
# is left alone. Signal bar, entry bar, direction and fill must not move.
def no_lookahead():
    from strategies.ema_cross import signals as ema
    fn = lambda g: ema(g, 2, 3)
    base = [F] * 10 + [(100, 105, 100, 105), (105, 106, 104, 105)] + [(105, 106, 104, 105)] * 3
    crash = list(base); crash[11] = (105, 105, 1, 1)
    crash[12:] = [(1, 2, 1, 1)] * 3
    a, _ = run(base, [0] * len(base), sl=500, tp=500, signal_fn=fn)
    b, _ = run(crash, [0] * len(crash), sl=500, tp=500, signal_fn=fn)
    first = lambda r: (r.trades[0] if len(r.trades) else None)
    def decision(r):
        t = first(r)
        if t is not None:
            return (t['signal_idx'].item(), t['entry_idx'].item(), t['direction'].item(), t['entry_price'].item())
        s, e, p, d, _ = r.open_trade
        return (s, e, d, p)
    check((10, 11, 1, 105.0), decision(a), 'decision at N (normal N+1)', bar=base[10])
    check((10, 11, 1, 105.0), decision(b), 'decision at N (absurd N+1)', bar=crash[11])


# 10, 11: two contracts = two scale-out legs, both targeted 10 points away.
def _pnl(d, bars, gross_each, comm, net_each):
    res, _ = run(bars, [d, 0, 0], sl=5, tp=10, comm=comm, target2_pts=10.0)
    check(2, len(res.trades), 'two contracts -> two closed rows')
    for t in res.trades:
        check(net_each, round(t['pnl_dollars'].item(), 2), 'net P&L per contract', trade=_t(t))
    check(round(2 * net_each, 2), round(float(res.trades['pnl_dollars'].sum()), 2), 'total net P&L')
    check(round(2 * gross_each, 2), round(float(res.trades['pnl_dollars'].sum()) + 2 * comm, 2), 'total gross P&L')


def long_pnl():
    # entry 100, exit 110, 2 contracts, $20/pt: gross $400; commission 5.24 each
    _pnl(1, [F, F, (101, 111, 100, 110)], 200.0, 5.24, 194.76)
    # slippage: fill 100.25, stop 95.25, exit 95.25 - 0.25 = 95.00: -5.25 pts
    res, _ = run([F, F, (100, 101, 94, 96)], [1, 0, 0], sl=5, tp=10, comm=5.24, slip=0.25)
    check(-110.24, round(one(res)['pnl_dollars'].item(), 2), 'net P&L with slippage + commission')


def short_pnl():
    # entry 110, exit 100, 2 contracts: gross $400
    bars = [(110,) * 4, (110,) * 4, (109, 110, 99, 100)]
    _pnl(-1, bars, 200.0, 5.24, 194.76)


# 12 + invariants, over one random synthetic market ------------------------------
def _market(seed=1, n=1500):
    rng = np.random.default_rng(seed)
    o = 20000 + np.cumsum(rng.integers(-8, 9, n)) * TICK
    c = o + rng.integers(-8, 9, n) * TICK
    h = np.maximum(o, c) + rng.integers(0, 12, n) * TICK
    l = np.minimum(o, c) - rng.integers(0, 12, n) * TICK
    sig = np.where(rng.random(n) < 0.05, rng.choice([-1, 1], n), 0)
    return [tuple(x) for x in np.c_[o, h, l, c]], list(sig)


def determinism():
    bars, sig = _market()
    a, _ = run(bars, sig, sl=3, tp=6, comm=5.24, slip=0.25)
    b, _ = run(bars, sig, sl=3, tp=6, comm=5.24, slip=0.25)
    check(True, len(a.trades) > 50, 'market produces trades')
    check(a.trades.tobytes(), b.trades.tobytes(), 'trade rows byte-identical')
    check(a.equity.tobytes(), b.equity.tobytes(), 'equity curve byte-identical')
    check(a.open_trade, b.open_trade, 'open position identical')


def invariants():
    bars, sig = _market(seed=2)
    res, _ = run(bars, sig, sl=3, tp=6, comm=5.24, slip=0.25)
    o, h, l, c = (np.array(x) for x in zip(*bars))
    seen = set()
    for t in res.trades:
        e, x, d = t['entry_idx'].item(), t['exit_idx'].item(), t['direction'].item()
        check(True, x >= e, 'exit before entry', trade=_t(t))
        check(False, e in seen, 'second closing row for one position', trade=_t(t))
        seen.add(e)
        if t['exit_reason'] == 2:
            reached = l[x] <= t['stop_price'] if d == 1 else h[x] >= t['stop_price']
            check(True, bool(reached), 'stop fill on a bar that never reached the stop',
                  bar=(o[x], h[x], l[x], c[x]), trade=_t(t))
        if t['exit_reason'] == 1:
            reached = h[x] >= t['target_price'] + TICK if d == 1 else l[x] <= t['target_price'] - TICK
            check(True, bool(reached), 'target fill on a bar that never traded through it',
                  bar=(o[x], h[x], l[x], c[x]), trade=_t(t))
    check(True, len(seen) > 50, 'market produces trades')


CASES = [long_entry, short_entry, long_target, long_stop, short_target,
         short_stop, stop_on_entry_bar, gap_through_stop, stop_and_target_same_bar, no_lookahead,
         long_pnl, short_pnl, determinism, invariants]
