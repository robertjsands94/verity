"""run_backtest — the one code path (SPEC 11, CONSTITUTION R13).

There is exactly one way to turn bars into results in this project, and it
runs all three declared periods. There is no period argument, no flag, no
"quick mode" and no single-period variant. A caller cannot ask for IS alone
because the function has no way to express the request.

Why this is a function and not a convention: a convention is a thing every
future call site has to remember. `run_simulation` is the raw njit kernel
over one array; it has no idea what a period is, and it never will. Anything
that calls it directly can produce a number from an undivided series. So the
kernel is fenced off — guard R13 allows it to be called from this module and
from the oracle/parity layer only, and everything else must come through
here, where three periods are structurally the only possible output.
"""

import numpy as np
import pandas as pd
from numba import njit

from rig.engine.simulator import TIE_NT8, run_simulation
from rig.L1_data.load import entry_ok_flags, session_end_flags, session_flags
from rig.periods import (FINAL_NAME, PERIOD_NAMES, FinalHoldoutError,
                          PeriodError, final_start, open_holdout, split)


class PeriodResult:
    """Trades and equity for exactly one declared period.

    Deliberately not constructible with a period name outside PERIOD_NAMES,
    so a merged or invented period cannot be smuggled into a result set.
    """

    __slots__ = ("period", "trades", "open_trade", "equity", "bars", "index",
                 "tie_count")

    def __init__(self, period, trades, open_trade, equity, bars, index,
                 tie_count):
        # FINAL is admitted only because run_final_backtest, behind a spent
        # ledger receipt, is the one constructor that names it.
        if period not in PERIOD_NAMES + (FINAL_NAME,):
            raise PeriodError(f"{period!r} is not a declared period")
        self.period = period
        self.trades = trades
        self.open_trade = open_trade
        self.equity = equity
        self.bars = bars
        self.index = index
        # SPEC 5 is policy, not a parameter (SPEC.md item 5). tie_count is a
        # reported diagnostic -- how many exits the stop-wins rule decided --
        # and nothing branches on it. There is no counterfactual run, because
        # there is no second policy to compare against.
        self.tie_count = tie_count

    @property
    def net_pnl(self):
        return float(self.trades['pnl_dollars'].sum()) if len(self.trades) else 0.0

    @property
    def n_trades(self):
        return int(len(self.trades))


class BacktestResult:
    """The three periods. Immutable in the way that matters: no adding a
    fourth, no dropping one, and no concatenating two into a blended total.

    `__len__` is 3 and iteration yields the declared names in time order, so
    a caller that loops gets all three or none.
    """

    def __init__(self, results, manifest):
        missing = [p for p in PERIOD_NAMES if p not in results]
        if missing:
            raise PeriodError(
                f"run_backtest produced no result for {missing}. A partial "
                f"backtest is not a result (SPEC 11).")
        extra = [p for p in results if p not in PERIOD_NAMES]
        if extra:
            raise PeriodError(f"unknown period(s) in result set: {extra}")
        self._r = {p: results[p] for p in PERIOD_NAMES}
        self.manifest = manifest

    def __getitem__(self, period):
        if period not in PERIOD_NAMES:
            raise PeriodError(f"{period!r} is not a declared period")
        return self._r[period]

    def __iter__(self):
        return iter(PERIOD_NAMES)

    def __len__(self):
        return len(PERIOD_NAMES)

    def items(self):
        return [(p, self._r[p]) for p in PERIOD_NAMES]

    def blended(self, *a, **k):
        """Refused on purpose.

        A blended total across IS and the holdouts is the number this whole
        mechanism exists to stop being reported. It is not omitted here by
        oversight; asking for it raises.
        """
        raise PeriodError(
            "a blended IS+OOS1+OOS2 total is not a reportable quantity "
            "(SPEC 11 clause 3). Report the three periods separately.")


def _contract_segments(f):
    """Split a period's frame into contiguous per-contract segments.

    Raw front-month series are concatenated contracts, so the price jumps at
    every roll. An EMA computed straight across that jump reacts to the roll,
    not to the market, and a position is never allowed to span one. Segmenting
    here means neither can happen -- and it happens inside run_backtest, so no
    caller has to remember to do it.

    A frame with no `contract` column (a synthetic test fixture) is one segment.
    """
    if 'contract' not in f.columns:
        return [f]
    # Contiguous runs by position, not a groupby: same segments, same order,
    # 6x cheaper. `body` is this call's own copy, so no two configs share one.
    c = f['contract'].values
    cut = np.concatenate([[0], np.flatnonzero(c[1:] != c[:-1]) + 1, [len(f)]])
    body = f.drop(columns=['contract'])
    return [body.iloc[cut[i]:cut[i + 1]] for i in range(len(cut) - 1)]


def _tie_indices(trades, high, low, tick):
    """Positions of trades closed on a bar where BOTH levels were touched.

    Deliberately computed here rather than imported from L4_metrics: RIG module
    5 forbids the engine knowing anything downstream of itself, and metrics are
    downstream. `tests/test_tie_sensitivity.py` asserts this agrees with
    `L4_metrics.stats.tie_positions` on real data, so the duplication cannot
    drift without a test failing.

    Mirrors the kernel: every bar, the entry bar included, is read by its
    high and low (SPEC 3, A30), and a target counts as reached only one tick
    through it (SPEC 4a, A31).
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
    return np.nonzero(np.isin(trades['exit_reason'], (1, 2)) & both)[0].tolist()


def flat_flags(index, flat_at):
    """A62: 1 on the bar whose New York clock reads `flat_at` (HHMM), else 0.
    A flatten bar like a session end: the position exits at its open and it
    admits no entry. 0 = off."""
    if not flat_at:
        return np.zeros(len(index), dtype=np.int8)
    ny = index.tz_convert('America/New_York')
    hhmm = np.asarray(ny.hour * 100 + ny.minute)
    return (hhmm == int(flat_at)).astype(np.int8)


def roll_flags(sess_end, ent_ok):
    """Copies of a non-final segment's flags with its last bar made a
    flatten bar that admits no entry (SPEC 12.6)."""
    se, ok = sess_end.copy(), ent_ok.copy()
    se[-1], ok[-1] = 1, 0
    return se, ok


def segment_ends(f):
    """Period positions of the last bar of every segment but the final one.
    These are the roll flatten bars, for the checks."""
    ends = np.cumsum([len(g) for g in _contract_segments(f)]) - 1
    return ends[:-1]


def _equity(trades, n_bars, starting_cash):
    pnl_per_bar = np.zeros(n_bars)
    for t in trades:
        pnl_per_bar[t['exit_idx']] += t['pnl_dollars']
    return starting_cash + np.cumsum(pnl_per_bar)


def _stop_scale(g, atr_len):
    """Per-bar multiplier on stop_pts and target_pts.

    atr_len == 0: all ones. The stop is in POINTS and the kernel multiplies by
    exactly 1.0, so every existing result is bit-identical.

    atr_len > 0: ATR(atr_len) / 10, so stop_pts and target_pts are read in
    TENTHS of ATR -- sl 15 is 1.5 x ATR. Wilder's smoothing, over bars up to
    and including the signal bar only, computed within this contract segment
    so a roll gap never enters it. NaN until atr_len bars exist; the kernel
    does not take a signal whose stop has no distance yet.
    """
    n = len(g)
    if not atr_len:
        return np.ones(n)
    h, l, c = g['high'].values, g['low'].values, g['close'].values
    pc = np.concatenate([[np.nan], c[:-1]])
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
    atr = np.full(n, np.nan)
    k = int(atr_len)
    if n >= k:
        atr[k - 1] = tr[:k].mean()
        _wilder(atr, tr, k)
    return atr / 10.0


def _struct_levels(g, spec, tick_size=0.25):
    """(long_level, short_level) per bar for a structural trail, or (None, None).

    Each value is KNOWN at the close of its bar -- nothing reads ahead:
      'fvg'    long: bottom of the latest bullish gap completed at or before i
               (high[j-2]); short: top of the latest bearish gap (low[j-2]).
      'piv:K'  long: low of the latest pivot low CONFIRMED by i (pivot p,
               strictly below K bars each side, usable from p + K); short:
               the latest confirmed pivot high.
    Computed per contract segment, so a roll gap never supplies a level.
    """
    if not spec:
        return None, None
    h, l = g['high'].values, g['low'].values
    n = len(g)
    lo_ev = np.full(n, np.nan)
    hi_ev = np.full(n, np.nan)
    if spec.startswith('hadoji:') or spec.startswith('cl:'):
        # A91. 'hadoji:BUF': the HA low (long) / high (short) - / + BUF, but ONLY on bars whose HA body is <= 30% of
        # their HA range (a doji); NaN elsewhere, so the stop moves on dojis only. 'cl:BUF': the bar's real close
        # - / + BUF points ("move on close only"). Both known at the bar's close; the kernel only ever tightens.
        b = float(spec.split(':')[1])
        t = float(tick_size)
        if spec.startswith('cl:'):
            c = g['close'].values
            return np.floor((c - b) / t + 1e-9) * t, np.ceil((c + b) / t - 1e-9) * t
        from rig.filters import heikin_ashi
        ho, hc = heikin_ashi(g)
        hh, hl = np.maximum(h, np.maximum(ho, hc)), np.minimum(l, np.minimum(ho, hc))
        dj = np.abs(hc - ho) <= 0.3 * (hh - hl)
        return (np.where(dj, np.floor((hl - b) / t + 1e-9) * t, np.nan),
                np.where(dj, np.ceil((hh + b) / t - 1e-9) * t, np.nan))
    if spec == 'ha' or spec.startswith('ha:'):
        # A61: the trail sits at each completed bar's Heikin Ashi low (long) /
        # high (short) -- known at that bar's close. A64: 'ha:BUF' sits BUF
        # points further away.
        from rig.filters import heikin_ashi
        ho, hc = heikin_ashi(g)
        b = float(spec.split(':')[1]) if ':' in spec else 0.0
        t = float(tick_size)   # A64: HA open/close are off-grid; a resting stop is not
        return (np.floor((np.minimum(l, np.minimum(ho, hc)) - b) / t + 1e-9) * t,
                np.ceil((np.maximum(h, np.maximum(ho, hc)) + b) / t - 1e-9) * t)
    if spec.startswith('ema:'):
        # A65: the stop rests at EMA(N) -/+ BUF, known at the bar's close; tightens only.
        from strategies.ema_cross import ema
        _, k, b = spec.split(':')
        e = ema(g['close'], int(k)).values
        t = float(tick_size)
        return (np.floor((e - float(b)) / t + 1e-9) * t, np.ceil((e + float(b)) / t - 1e-9) * t)
    if spec.startswith('ut:'):
        # A64: UT Bot trail. close -/+ KV x Wilder ATR(N), known at the bar's
        # close; the kernel only ever tightens it.
        _, kv, k = spec.split(':')
        k = int(k)
        c = g['close'].values
        pc = np.concatenate(([c[0]], c[:-1]))
        tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
        atr = np.full(n, np.nan)
        if n >= k:
            atr[k - 1] = tr[:k].mean()
            _wilder(atr, tr, k)
        t = float(tick_size)   # a resting stop sits on the tick grid, away from price
        return (np.floor((c - float(kv) * atr) / t + 1e-9) * t,
                np.ceil((c + float(kv) * atr) / t - 1e-9) * t)
    if spec.startswith('chand:'):
        # A80: chandelier trail. long: highest high of the last N bars - K x Wilder ATR(N); short: lowest low + K x ATR.
        # Known at the bar's close (window ends at i); the kernel only ever tightens it.
        _, k, kv = spec.split(':')
        k = int(k)
        c = g['close'].values
        pc = np.concatenate(([c[0]], c[:-1]))
        tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
        atr = np.full(n, np.nan)
        if n >= k:
            atr[k - 1] = tr[:k].mean()
            _wilder(atr, tr, k)
        hh = pd.Series(h).rolling(k, min_periods=k).max().values
        ll = pd.Series(l).rolling(k, min_periods=k).min().values
        t = float(tick_size)
        return (np.floor((hh - float(kv) * atr) / t + 1e-9) * t,
                np.ceil((ll + float(kv) * atr) / t - 1e-9) * t)
    if spec.startswith('rk:'):
        # A63: renko trail. Bricks are built from 1m CLOSES (rig.filters.renko_bricks), so
        # the level is known at the bar's close; stop = latest brick close -/+ K bricks.
        from rig.filters import renko_bricks
        _, size, k = spec.split(':')
        lv = renko_bricks(g['close'].values, float(size))[0]
        return lv - int(k) * float(size), lv + int(k) * float(size)
    if spec == 'fvg':
        if n >= 3:
            bull = l[2:] > h[:-2]
            bear = h[2:] < l[:-2]
            lo_ev[2:][bull] = h[:-2][bull]
            hi_ev[2:][bear] = l[:-2][bear]
    elif spec.startswith('pbt:'):
        # A89: PB1 structure trail. On a bar that closes green above the prior high after a pullback bar (prior bar red
        # or a lower low), the long stop may move to the lowest low of the last N bars - BUF ticks (mirror short).
        # NaN on every other bar: no ffill -- the trail only acts on trigger bars.
        _, k, bt = spec.split(':')
        k, b = int(k), int(bt) * tick_size
        o, c = g['open'].values, g['close'].values
        h1, l1, l2 = np.r_[np.nan, h[:-1]], np.r_[np.nan, l[:-1]], np.r_[np.nan, np.nan, l[:-2]]
        o1, c1, h2 = np.r_[np.nan, o[:-1]], np.r_[np.nan, c[:-1]], np.r_[np.nan, np.nan, h[:-2]]
        trig_l = ((c1 < o1) | (l1 < l2)) & (c > o) & (c > h1)
        trig_s = ((c1 > o1) | (h1 > h2)) & (c < o) & (c < l1)
        lo_pv = pd.Series(l).rolling(k, min_periods=1).min().values - b
        hi_pv = pd.Series(h).rolling(k, min_periods=1).max().values + b
        return np.where(trig_l, lo_pv, np.nan), np.where(trig_s, hi_pv, np.nan)
    elif spec.startswith('piv:'):
        k = int(spec.split(':')[1])
        w = 2 * k + 1
        if n >= w:
            # strict, as ta.pivothigh: above EVERY other bar in the window
            c = np.arange(k, n - k)
            is_ph = np.ones(len(c), bool)
            is_pl = np.ones(len(c), bool)
            for d in range(1, k + 1):
                is_ph &= (h[c] > h[c - d]) & (h[c] > h[c + d])
                is_pl &= (l[c] < l[c - d]) & (l[c] < l[c + d])
            lo_ev[c[is_pl] + k] = l[c[is_pl]]
            hi_ev[c[is_ph] + k] = h[c[is_ph]]
    else:
        raise ValueError(f"unknown structural trail {spec!r}; 'fvg', 'piv:K', 'ha' or 'rk:B:K'")
    return (pd.Series(lo_ev).ffill().values, pd.Series(hi_ev).ffill().values)


@njit(cache=True)
def _wilder(atr, tr, k):
    """Wilder's recursion from atr[k-1] onward, in place.

    The same expression the Python loop evaluated, in the same order; numba
    without fastmath is IEEE-identical. It was 26% of an ATR config.
    """
    a = 1.0 / k
    for i in range(k, len(atr)):
        atr[i] = atr[i - 1] + a * (tr[i] - atr[i - 1])


def _pb1_arrays(g, pb1, tick):
    """A87 / A88: PB1 levels per bar (rig.pb1_levels), pb1 = (lookback, buffer ticks, ema length, expiry, mode):
    (stop long = pullback low - buffer, stop short = pullback high + buffer, buy-stop = peak + 1 tick,
    sell-stop = trough - 1 tick, cancel long = close < EMA, cancel short = close > EMA). Known at each bar's close."""
    from rig.pb1_levels import levels
    lb, buft, el = int(pb1[0]), int(pb1[1]), int(pb1[2])
    o, h, l, c = (g[x].values.astype(float) for x in ('open', 'high', 'low', 'close'))
    L = levels(o, h, l, c, ema_len=el, lookback=lb)
    b = buft * tick
    return (L['pb_low'] - b, L['pb_high'] + b, L['peak'] + tick, L['trough'] - tick, c < L['ema'], c > L['ema'])


def _imp_arrays(g, imp, tick):
    """A107: IMPULSE order levels per 1m bar (rig.impulse_levels.minute_orders), imp = (tf, rr): (stop long, stop short,
    buy-stop, sell-stop, cancel long, cancel short), the A88 tuple order. Expiry = tf 1m bars (candle 3)."""
    from rig.impulse_levels import minute_orders
    return minute_orders(g, int(imp[0]), float(tick))


def _pb1_half(g, k):
    """A89 half-risk flags: a closed bar in the trade's direction with body >= k x ATR(14) (RMA)."""
    from rig.pb1_levels import levels
    o, h, l, c = (g[x].values.astype(float) for x in ('open', 'high', 'low', 'close'))
    atr = levels(o, h, l, c)['atr']
    big = np.abs(c - o) >= k * np.nan_to_num(atr, nan=np.inf)
    return big & (c > o), big & (c < o)


def _nt8_stop(g, nt8_stop):
    """A86: NT8-style stop LEVEL fixed at the signal bar's close. nt8_stop = (mode, fixed, buffer, max):
    mode 1 = trigger candle (long: low - buffer), mode 2 = fixed (long: close - fixed); max > 0 caps the distance
    from the signal CLOSE (long: max(level, close - max)). Mirror for shorts. Known at the signal bar's close."""
    mode, fx, buf, mx = int(nt8_stop[0]), float(nt8_stop[1]), float(nt8_stop[2]), float(nt8_stop[3])
    h, l, c = g['high'].values, g['low'].values, g['close'].values
    lo, hi = (l - buf, h + buf) if mode == 1 else (c - fx, c + fx)
    if mx > 0:
        lo, hi = np.maximum(lo, c - mx), np.minimum(hi, c + mx)
    return lo, hi


def _lsx_stop(g, lsx, tick_size):
    """A99: LSFVG stop LEVEL at the signal bar = the inverted FVG's edge -/+ BUFT ticks (rig.lsfvg_levels, the same
    function strategies/lsfvg.py inverts with). lsx = (tf, gap, age, buft, rr). NaN off inversion bars (no trade)."""
    from rig.lsfvg_levels import minute_stops, minute_stops2
    if len(lsx) > 5 and lsx[5]:          # A106: LSFVG2 (gap in points, sl 1 inverted / 2 recent)
        return minute_stops2(g, int(lsx[0]), float(lsx[1]), int(lsx[5]), float(lsx[3]) * float(tick_size))
    return minute_stops(g, int(lsx[0]), float(lsx[1]), int(lsx[2]), float(lsx[3]) * float(tick_size))


def _fvg_arrays(g, fvg_levels):
    """A84 / A85: per-bar FVG-LIQ levels of the last closed TF candle (rig.fvg_levels), for one contract segment:
    (stop long, stop short, target long, target short, limit long, limit short). fvg_levels = (tf, k, mode, rr):
    mode 0 = stop beyond the gap (its far edge), 1 = beyond candle 1."""
    from rig.fvg_levels import minute_levels
    tf, k, mode = int(fvg_levels[0]), int(fvg_levels[1]), int(fvg_levels[2])
    glo, ghi, c1lo, c1hi, up, dn, eup, edn = minute_levels(g, tf, k)
    slo, shi = (glo, ghi) if mode == 0 else (c1lo, c1hi)
    return (np.asarray(slo, float), np.asarray(shi, float), np.asarray(up, float), np.asarray(dn, float),
            np.asarray(eup, float), np.asarray(edn, float))


def _ha_stop(g, ha_rr):
    """(HA low, HA high) per bar of the segment for the A61 stop, or (None, None)."""
    if not ha_rr:
        return None, None
    from rig.filters import heikin_ashi
    ho, hc = heikin_ashi(g)
    h, l = g['high'].values, g['low'].values
    return np.minimum(l, np.minimum(ho, hc)), np.maximum(h, np.maximum(ho, hc))


def _stop_entry_levels(g, stop_entry, tick):
    """A77: OCO stop-entry levels per bar -- one tick beyond the highest high / lowest low of
    the K bars ENDING at that bar (all closed when the signal fires). (None, None) when off."""
    if not stop_entry[0]:
        return None, None
    k = int(stop_entry[0])
    hi = g['high'].rolling(k, min_periods=k).max().values + tick
    lo = g['low'].rolling(k, min_periods=k).min().values - tick
    return hi.astype(np.float64), lo.astype(np.float64)


def _candle_stop(g, cstop, tick):
    """A64: (low, high) of the trigger candle -- the last N bars ending at the
    signal bar -- one tick beyond, known at the signal bar's close."""
    n = int(cstop[1])
    lo = g['low'].rolling(n, min_periods=1).min().values - tick
    hi = g['high'].rolling(n, min_periods=1).max().values + tick
    return lo, hi


def _or_levels(g, or_stop):
    """A67: (OR low, OR high) per bar for the A64 candle-stop path: the ET opening range of
    1m bars whose open is in [HHMM, HHMM + MIN) that day, known only once that window has
    closed (NaN before it, and NaN on a day whose window printed no bar)."""
    hhmm, minutes = int(or_stop[0]), int(or_stop[1])
    et = g.index.tz_convert('America/New_York')
    mod = np.asarray(et.hour * 60 + et.minute)
    start = (hhmm // 100) * 60 + hhmm % 100
    inw = (mod >= start) & (mod < start + minutes)
    day = pd.Series(et.normalize().asi8)
    s = pd.DataFrame({'h': np.where(inw, g['high'].values, np.nan), 'l': np.where(inw, g['low'].values, np.nan), 'd': day})
    hi = s.groupby('d').h.transform('max').values
    lo = s.groupby('d').l.transform('min').values
    done = mod >= start + minutes
    return np.where(done, lo, np.nan), np.where(done, hi, np.nan)


def _day_ids(g, day_caps):
    """A65: ET calendar day per bar (int), or None when no daily cap is set."""
    if not (day_caps[0] or day_caps[1]):
        return None
    return np.asarray(g.index.tz_convert('America/New_York').normalize().asi8 // 86_400_000_000_000,
                      dtype=np.int64)


def _lock_arrays(ladder):
    """((trigger, lock), ...) -> (trig array, lock array), or (None, None)."""
    if not ladder:
        return None, None
    a = np.asarray(ladder, dtype=np.float64).reshape(-1, 2)
    return a[:, 0].copy(), a[:, 1].copy()


def _period_result(name, f, *, signal_fn, stop_pts, target_pts, point_value,
                   commission, slippage, tick_size, starting_cash,
                   be_trigger_pts, be_offset_pts, trail_pts, exit_on_opposite,
                   atr_len, target2_pts, struct_trail='', long_only=0,
                   step_trigger_pts=0.0, step_trail_pts=0.0, lock_ladder=(),
                   close_be=(0, 0.0, 0), ha_rr=0.0, runner=0, flat_at=0,
                   cstop=(0.0, 0), runner_keep=0.0, day_caps=(0, 0),
                   or_stop=(0, 0, 0.0), time_exit=0, stop_entry=(0, 0, 0.0), ber_k=0.0, ctime_exit=(0, 0.0),
                   fvg_levels=(0, 0, 0, 0.0), pivot_target=0, limit_entry=0, nt8_stop=(0, 0.0, 0.0, 0.0),
                   pb1=(0, 0, 0, 0, 0), pb1_half=0.0, trk_k=0.0, lsx=(0, 0.0, 0, 0.0, 0.0, 0), imp=(0, 0.0)):
    """One period, under SPEC 5. There is no other way to run one.

    Called for the three research periods by run_backtest, and for the final
    holdout by run_final_backtest, which needs a ledger receipt to call it.
    """
    seg_trades, seg_pnl, open_trade = [], [], None
    offset = 0

    segs = _contract_segments(f)
    for n_seg, g in enumerate(segs):
        sig = np.asarray(signal_fn(g), dtype=np.int8)
        if len(sig) != len(g):
            raise PeriodError(
                f"signal_fn returned {len(sig)} signals for {len(g)} bars")

        # SPEC 12.2: the last bar of each halt-separated session, and
        # which bars may hold an entry at all (A20).
        # One call, memoised on the index contents: these arrays are the
        # same for every config over the same bars, and recomputing them
        # per run was 54% of the total cost.
        sess_end, ent_ok, _ = session_flags(g.index)
        if n_seg < len(segs) - 1:
            # SPEC 12.6: the segment's last bar ends the contract, so it
            # flattens and cannot hold an entry. The cached flags are
            # shared and read-only; this segment gets its own copy.
            sess_end, ent_ok = roll_flags(sess_end, ent_ok)
        if flat_at:
            ff = flat_flags(g.index, flat_at)
            sess_end = np.maximum(sess_end, ff).astype(sess_end.dtype)
            ent_ok = np.where(ff == 1, 0, ent_ok).astype(ent_ok.dtype)
        fv = _fvg_arrays(g, fvg_levels) if fvg_levels[0] else None
        pb = _pb1_arrays(g, pb1, tick_size) if pb1[0] else (_imp_arrays(g, imp, tick_size) if imp[0] else None)
        px, m1 = bool(pb1[0] or imp[0]), bool((pb1[0] and pb1[4] == 1) or imp[0])   # A107 rides the A88 stop-order path
        tr, ot = run_simulation(
            g['open'].values, g['high'].values, g['low'].values,
            g['close'].values, sig, sess_end, ent_ok, stop_pts, target_pts,
            point_value, commission, slippage, TIE_NT8,
            _stop_scale(g, atr_len),
            float(tick_size),
            be_trigger_pts, be_offset_pts, trail_pts,
            int(exit_on_opposite), float(target2_pts),
            *_struct_levels(g, struct_trail, tick_size), int(long_only),
            float(step_trigger_pts), float(step_trail_pts),
            *_lock_arrays(lock_ladder), int(close_be[0]), float(close_be[1]),
            int(close_be[2]),
            *(_lsx_stop(g, lsx, tick_size) if lsx[0] else pb[0:2] if px else _nt8_stop(g, nt8_stop) if nt8_stop[0] else fv[0:2] if fvg_levels[0] else (_or_levels(g, or_stop) if or_stop[0] else
              (_candle_stop(g, cstop, tick_size) if cstop[0] else _ha_stop(g, ha_rr)))),
            float(lsx[4] if lsx[0] else imp[1] if imp[0] else 0.0 if pb1[0] else fvg_levels[3] if fvg_levels[0] else (or_stop[2] if or_stop[0] else (cstop[2] if cstop[0] and len(cstop) > 2 else ha_rr))), int(runner),
            float(1e9 if (lsx[0] or or_stop[0] or fvg_levels[0] or nt8_stop[0] or px) else cstop[0]), float(runner_keep),
            _day_ids(g, day_caps), int(day_caps[0]), int(day_caps[1]), int(time_exit),
            int(stop_entry[1]), *_stop_entry_levels(g, stop_entry, tick_size), float(stop_entry[2]),
            float(ber_k), int(ctime_exit[0]), float(ctime_exit[1]),
            *(fv[2:4] if (fvg_levels[0] and pivot_target) else (None, None)),
            *((int(imp[0]) if imp[0] else int(pb1[3]) if pb1[4] == 1 else 0, pb[3], pb[2]) if px else
              (int(limit_entry if fvg_levels[0] else 0), *((fv[5], fv[4]) if fvg_levels[0] else (None, None)))),
            int(1 if m1 else 0),
            *((pb[4], pb[5]) if m1 else (None, None)),
            *(_pb1_half(g, pb1_half) if pb1_half > 0 else (None, None)), trk_k=float(trk_k))

        pb = np.zeros(len(g))
        for t in tr:
            pb[int(t['exit_idx'])] += t['pnl_dollars']
        seg_pnl.append(pb)

        # run_simulation indexes within the segment it was given. Once the
        # segments are concatenated, those indices address the wrong bars.
        # Rebase them onto the period so that a trade's entry_idx indexes
        # the period's own arrays -- which is what every consumer
        # downstream (checks, metrics, attacks, report) assumes.
        tr = tr.copy()
        for col in ('signal_idx', 'entry_idx', 'exit_idx'):
            tr[col] = tr[col] + offset
        seg_trades.append(tr)
        offset += len(g)
        open_trade = ot          # only the last segment can end open

    trades = np.concatenate(seg_trades) if seg_trades else seg_trades
    equity = starting_cash + np.cumsum(np.concatenate(seg_pnl))

    # Diagnostic only: how many exits the SPEC 5 rule decided.
    n_ties = len(_tie_indices(trades, f['high'].values, f['low'].values,
                              float(tick_size)))
    return PeriodResult(period=name, trades=trades, open_trade=open_trade,
                        equity=equity, bars=len(f), index=f.index,
                        tie_count=n_ties)


def run_final_backtest(frame, signal_fn, stop_pts, target_pts, point_value,
                       commission, slippage, *, tick_size, receipt,
                       starting_cash=100000.0, be_trigger_pts=0.0,
                       be_offset_pts=0.0, trail_pts=0.0, exit_on_opposite=0,
                       atr_len=0, target2_pts=0.0, struct_trail='', long_only=0,
                       step_trigger_pts=0.0, step_trail_pts=0.0, lock_ladder=(),
                       close_be=(0, 0.0, 0), ha_rr=0.0, runner=0, flat_at=0,
                   cstop=(0.0, 0), runner_keep=0.0, day_caps=(0, 0),
                   or_stop=(0, 0, 0.0), time_exit=0, stop_entry=(0, 0, 0.0), ber_k=0.0, ctime_exit=(0, 0.0),
                   fvg_levels=(0, 0, 0, 0.0), pivot_target=0, limit_entry=0, nt8_stop=(0, 0.0, 0.0, 0.0),
                   pb1=(0, 0, 0, 0, 0), pb1_half=0.0, trk_k=0.0, lsx=(0, 0.0, 0, 0.0, 0.0, 0), imp=(0, 0.0)):
    """The final holdout (SPEC 11.6), for ONE strategy, once.

    `receipt` is the ledger entry rig/final.py wrote BEFORE this ran. It is
    spent here: a receipt cannot be used twice, and there is no other way in.
    The simulation itself is `_period_result`, the same code the research
    periods run -- a holdout measured by a second implementation would be
    measuring the implementation.
    """
    from rig.final import Receipt
    if not isinstance(receipt, Receipt):
        raise FinalHoldoutError(
            "run_final_backtest needs the Receipt rig.final.evaluate_final "
            "writes to the ledger first. Call evaluate_final().")
    receipt.spend()
    if not tick_size:
        raise ValueError("tick_size is required (SPEC 4a)")
    if len(frame) and frame.index.min() < final_start():
        raise FinalHoldoutError("run_final_backtest was handed research bars")
    return _period_result(FINAL_NAME, frame, signal_fn=signal_fn,
                          stop_pts=stop_pts, target_pts=target_pts,
                          point_value=point_value, commission=commission,
                          slippage=slippage, tick_size=tick_size,
                          starting_cash=starting_cash,
                          be_trigger_pts=be_trigger_pts,
                          be_offset_pts=be_offset_pts, trail_pts=trail_pts,
                          exit_on_opposite=exit_on_opposite, atr_len=atr_len,
                          target2_pts=target2_pts, struct_trail=struct_trail,
                          long_only=long_only, step_trigger_pts=step_trigger_pts,
                          step_trail_pts=step_trail_pts, lock_ladder=lock_ladder,
                          close_be=close_be, ha_rr=ha_rr, runner=runner, flat_at=flat_at,
              cstop=cstop, runner_keep=runner_keep, day_caps=day_caps,
              or_stop=or_stop, time_exit=time_exit, stop_entry=stop_entry, ber_k=ber_k, trk_k=trk_k, ctime_exit=ctime_exit,
              fvg_levels=fvg_levels, pivot_target=pivot_target, limit_entry=limit_entry, nt8_stop=nt8_stop,
              pb1=pb1, pb1_half=pb1_half, lsx=lsx, imp=imp)


def run_backtest(df, signal_fn, stop_pts, target_pts, point_value,
                 commission, slippage, *, tick_size, hypothesis=None,
                 starting_cash=100000.0, ledger_path=None, record_holdouts=False,
                 be_trigger_pts=0.0, be_offset_pts=0.0, trail_pts=0.0,
                 exit_on_opposite=0, atr_len=0, target2_pts=0.0, struct_trail='',
                 long_only=0, step_trigger_pts=0.0, step_trail_pts=0.0,
                 lock_ladder=(), close_be=(0, 0.0, 0), ha_rr=0.0, runner=0, flat_at=0,
                   cstop=(0.0, 0), runner_keep=0.0, day_caps=(0, 0),
                   or_stop=(0, 0, 0.0), time_exit=0, stop_entry=(0, 0, 0.0), ber_k=0.0, ctime_exit=(0, 0.0),
                   fvg_levels=(0, 0, 0, 0.0), pivot_target=0, limit_entry=0, nt8_stop=(0, 0.0, 0.0, 0.0),
                   pb1=(0, 0, 0, 0, 0), pb1_half=0.0, trk_k=0.0, lsx=(0, 0.0, 0, 0.0, 0.0, 0), imp=(0, 0.0)):
    """Run all three declared periods. Returns a BacktestResult or raises.

    `signal_fn(frame) -> np.ndarray of -1/0/1`, called once per period on that
    period's frame only. Signals are NOT computed on the full series and then
    sliced: an EMA carried across a boundary would give a period knowledge of
    the bars before it, which is the leak the split exists to prevent.

    commission and slippage have no defaults (CONSTITUTION R7), and neither
    does tick_size: a target fills only one tick through its level (SPEC 4a),
    so the tick is part of the fill model, not a detail of ATR snapping.

    A position open on the last bar of a contract segment is flattened at
    that bar's open like a session exit (SPEC 12.6, A32). A position may not
    span a roll, and one that did used to vanish from the results.

    SPEC 13 stop management is OFF unless asked for: with be_trigger_pts and
    trail_pts at 0 the stop never moves and the engine behaves exactly as items
    1-12 describe. The stop tested at a bar is always the one fixed by earlier
    bars (SPEC 13.4), so no intrabar ordering is ever guessed.

    SPEC 5 (A55) -- a bar that touches both the stop and the target is walked in
    NinjaTrader 8's Standard fill order, and the side reached first fills -- is
    policy, not a parameter. There is no argument here that selects a tie
    resolution and no counterfactual run against the other side, because
    "what if the tie went the other way" is not a question this rig answers.
    Each PeriodResult reports `tie_count` as a diagnostic: how many exits the
    rule decided. Nothing branches on it.

    record_holdouts=True writes the single-use ledger entries (SPEC 11
    clause 4) and requires `hypothesis`. It is off by default so that
    engineering runs and tests do not spend a real window.
    """
    frames = split(df)
    if not tick_size:
        raise ValueError("tick_size is required: target fills (SPEC 4a) and "
                         "ATR snapping (A16) both read it")

    if record_holdouts and not hypothesis:
        raise PeriodError(
            "record_holdouts=True requires a named hypothesis: the manifest "
            "must say which hypothesis opened which window (SPEC 11 clause 4)")

    kw = dict(signal_fn=signal_fn, stop_pts=stop_pts, target_pts=target_pts,
              point_value=point_value, commission=commission,
              slippage=slippage, tick_size=tick_size,
              starting_cash=starting_cash, be_trigger_pts=be_trigger_pts,
              be_offset_pts=be_offset_pts, trail_pts=trail_pts,
              exit_on_opposite=exit_on_opposite, atr_len=atr_len,
              target2_pts=target2_pts, struct_trail=struct_trail,
              long_only=long_only, step_trigger_pts=step_trigger_pts,
              step_trail_pts=step_trail_pts, lock_ladder=lock_ladder,
              close_be=close_be, ha_rr=ha_rr, runner=runner, flat_at=flat_at,
              cstop=cstop, runner_keep=runner_keep, day_caps=day_caps,
              or_stop=or_stop, time_exit=time_exit, stop_entry=stop_entry, ber_k=ber_k, trk_k=trk_k, ctime_exit=ctime_exit,
              fvg_levels=fvg_levels, pivot_target=pivot_target, limit_entry=limit_entry, nt8_stop=nt8_stop,
              pb1=pb1, pb1_half=pb1_half, lsx=lsx, imp=imp)
    results = {name: _period_result(name, frames[name], **kw)
               for name in PERIOD_NAMES}

    from rig.periods import manifest_entry
    manifest = manifest_entry(f"{len(df)}:{df.index[0]}:{df.index[-1]}")
    manifest["hypothesis"] = hypothesis

    if record_holdouts:
        manifest["holdouts_opened"] = [
            open_holdout(hypothesis, p, ledger_path=ledger_path)
            for p in ("OOS1", "OOS2")]

    return BacktestResult(results, manifest)
