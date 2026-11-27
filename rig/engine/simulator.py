import numpy as np
from numba import njit

trade_dtype = np.dtype([
    ('signal_idx', np.int32),
    ('entry_idx', np.int32),
    ('entry_price', np.float64),
    ('direction', np.int8),
    ('stop_price', np.float64),
    ('target_price', np.float64),
    ('exit_idx', np.int32),
    ('exit_price', np.float64),
    ('exit_reason', np.int8),
    ('bars_held', np.int32),
    ('r_multiple', np.float64),
    ('pnl_dollars', np.float64)
])

# tie_resolution: which side wins a bar where the stop AND the target are both
# touched. SPEC 5 (since A55) is NT8's Standard fill order, TIE_NT8, and that is
# the only value backtest.py passes. TIE_STOP and TIE_TARGET are kernel-level
# alternatives kept for engine tests; no public entry point can select them. Numeric because this is an njit kernel;
# engine/backtest.py owns the 'stop'/'target' spelling.
TIE_STOP = 0
TIE_TARGET = 1
# A55: NinjaTrader 8's Standard fill resolution. The bar is walked open ->
# nearer extreme -> farther extreme -> close; the level on the side visited
# first fills. This is what backtest.py passes.
TIE_NT8 = 2


# cache=True writes the compiled kernel to disk. Without it every worker
# process in a parallel sweep pays the full JIT compile again, which on a
# 10-core run costs more than the parallelism buys back.
@njit(cache=True)
def run_simulation(open_arr, high_arr, low_arr, close_arr, signal_arr, session_end,
                   entry_ok,
                   stop_pts, target_pts, point_value, commission, slippage,
                   tie_resolution, scale_arr, tick_size,
                   be_trigger_pts=0.0, be_offset_pts=0.0, trail_pts=0.0,
                   exit_on_opposite=0, target2_pts=0.0,
                   trail_long_arr=None, trail_short_arr=None, long_only=0,
                   step_trigger_pts=0.0, step_trail_pts=0.0,
                   lock_trig=None, lock_lvl=None,
                   bec_n=0, bec_off=0.0, bed_n=0,
                   ha_lo_arr=None, ha_hi_arr=None, ha_rr=0.0, runner=0,
                   cstop_cap=0.0, runner_keep=0.0,
                   day_arr=None, day_max_trades=0, day_max_losses=0,
                   time_exit_bars=0, se_bars=0, se_hi_arr=None, se_lo_arr=None, se_rr=0.0,
                   ber_k=0.0, ct_bars=0, ct_x=0.0, tgt_hi_arr=None, tgt_lo_arr=None,
                   lim_bars=0, lim_hi_arr=None, lim_lo_arr=None, ent_stop=0,
                   cancel_long_arr=None, cancel_short_arr=None, hr_long_arr=None, hr_short_arr=None, trk_k=0.0):
    # STOP-ENTRY OCO (A77). se_hi_arr is not None and se_bars > 0: a signal (either
    # sign) at bar j's close ARMS a buy stop at se_hi_arr[j] and a sell stop at
    # se_lo_arr[j] (NaN = that side off) for bars j+1 .. j+se_bars while flat. The
    # first side traded fills at max(level, open) + slippage (mirror short); the
    # stop is the OTHER order's level; target = se_rr x that distance (no target
    # when se_rr >= 1000). A bar through both levels takes the side nearer its open
    # and the same-bar stop check then closes it. Off (None): kernel unchanged.
    # LEVEL TARGET (A84). tgt_hi_arr / tgt_lo_arr given: the target is that level at the SIGNAL bar (long: tgt_hi,
    # short: tgt_lo), snapped to the tick, when it is at least one tick beyond the fill; else the target is unchanged.
    # LIMIT ENTRY (A85). lim_bars > 0: a signal at bar j rests a LIMIT order at lim_lo_arr[j] (long: buy when the low
    # trades at or through it) / lim_hi_arr[j] (short) for bars j+1 .. j+lim_bars while flat; fill = min(level, open)
    # + slippage (mirror short). Stop = the candle-stop arrays at j (ha_lo / ha_hi), target as A84 or target_pts.
    # A level already beyond the stop, or NaN, cancels the order. Off (0): the kernel is unchanged.
    # STOP-ORDER ENTRY (A88). ent_stop == 1 turns the A85 resting order into a STOP order: long fills when the high
    # trades at or through lim_lo_arr[j] (the buy-stop level), at max(level, open) + slippage (mirror short).
    # cancel_long_arr / cancel_short_arr (bool per bar, optional): an unfilled order is cancelled on a bar that closes
    # with the flag set (decided after that bar's fill check). Off (0 / None): the A85 limit order, unchanged.
    # HALF-RISK (A89). hr_long_arr / hr_short_arr (bool per bar): once per trade, on a closed bar after the entry bar
    # with the flag set, the stop moves to halfway between entry and stop (tighten only). None = off.
    # CONDITIONAL TIME EXIT (A83). ct_bars > 0: exactly ct_bars bars after the entry bar, if the
    # PREVIOUS bar closed at or beyond -ct_x x the initial risk (|entry - initial stop|) against the
    # trade, the position is closed at this bar's open (exit_reason 4), as the A68 time exit.
    # 0 = off: the kernel is unchanged.
    # TIME EXIT (A68). time_exit_bars > 0: a position still open N bars after its
    # entry bar is closed at the OPEN of bar entry_idx + N, a market order (slippage),
    # recorded as exit_reason 4 (market exit at the open, as the opposite-signal exit).
    # DAILY CAPS (A65). day_arr[i] = the bar's ET calendar day. No new entry once
    # day_max_trades entries were made that day, or day_max_losses entries closed
    # their FIRST contract at a loss. 0 = no cap; None = off, kernel unchanged.
    # CANDLE STOP (A64). cstop_cap > 0: ha_lo_arr/ha_hi_arr carry the trigger
    # candle's REAL low/high (one tick beyond); the stop sits there, never
    # further than cstop_cap from the fill; the target stays target_pts, or with
    # ha_rr > 0 (A66) is ha_rr x that stop distance.
    # RUNNER KEEP (A64): with runner, at TP1 the stop goes to entry minus
    # runner_keep x the initial risk (0 = entry, as A61; 0.5 = half risk).
    # HA STOP (A61). ha_lo_arr/ha_hi_arr given: the stop is the SIGNAL bar's
    # Heikin Ashi low (long) / high (short), snapped outward to the tick, and
    # the first target is ha_rr x that distance from the REAL fill. A signal
    # whose fill is already at or past that level is not taken. RUNNER (A61):
    # when contract 1 takes its target, the stop moves to entry and, from
    # then on only, the structural trail moves it.
    # CLOSE-BASED BREAKEVEN (A60). bec_n > 0: once bec_n CONSECUTIVE bars
    # close more than bec_off points beyond entry (in the trade's favour), the
    # stop moves to entry. bed_n > 0: once bed_n consecutive candles close in
    # the trade's direction (close > open for a long), the stop moves to entry.
    # A close is known at the end of its bar, so the stop applies from the
    # NEXT bar -- the SPEC 13.4 timing breakeven already has. 0 = off.
    # LOCK LADDER (A59). lock_trig[k] / lock_lvl[k]: once the best price is
    # lock_trig[k] points in profit, the stop is at least entry + lock_lvl[k]
    # (long; mirrored short). Same SPEC 13.4 timing as breakeven: decided by
    # bars strictly before the one tested. None = off, the kernel unchanged.
    # STEPPED TRAIL (A58). Once the best price is step_trigger_pts in profit,
    # the trail distance becomes step_trail_pts (from trail_pts, or from no
    # trail at all). Same SPEC 13.4 timing as the trail. 0 = off, unchanged.
    # LONG ONLY (A57). 1 = a -1 never OPENS a position; it can still close a
    # long through exit_on_opposite. 0 = both sides, exactly as before.
    # STRUCTURAL TRAIL (A56). trail_long_arr[i] / trail_short_arr[i] are a
    # level KNOWN at the close of bar i (last bullish-gap bottom, last
    # confirmed pivot low, ...). On a no-exit bar the stop moves to it for the
    # NEXT bar, favourable direction only, and only while price is still on
    # the right side of it. None = off, and the kernel is unchanged.
    # SCALE-OUT (AMENDMENTS A18). target2_pts > 0 adds a SECOND contract to
    # every entry: same fill, same stop, same breakeven/trail, its own target.
    # Each contract closes as its own trade row -- commission charged per
    # contract -- and the position is flat, and a new entry allowed, only once
    # BOTH are closed. target2_pts == 0 is one contract, exactly as before.
    n = len(open_arr)
    out = np.zeros(2 * n, dtype=trade_dtype)
    trade_count = 0

    in_position = False
    leg_open = np.zeros(2, dtype=np.bool_)
    leg_target = np.zeros(2, dtype=np.float64)
    n_legs = 2 if target2_pts > 0.0 else 1

    direction = 0
    entry_price = 0.0
    risk0 = 0.0
    stop_price = 0.0
    target_price = 0.0
    stop_dist = 1.0
    signal_idx = -1
    entry_idx = -1

    # SPEC 13. best_price is the most favourable extreme seen on bars STRICTLY
    # BEFORE the current one, which is what makes 13.4 work: the stop tested at
    # bar i was fixed before bar i opened, so no intrabar ordering is guessed.
    best_price = 0.0
    be_done = False
    # BREAKEVEN IN R (A81). ber_k > 0: each trade's breakeven trigger is ber_k x ITS OWN initial stop distance
    # (|entry - stop| at the fill, after cstop / orstop / sentry set it); 0 = the points trigger be_trigger_pts.
    be_trig = be_trigger_pts
    # DELAYED TRAIL (A90). trk_k > 0: the structural trail may move the stop only once the trade has been
    # +trk_k x its own initial risk (risk0) at some bar's high (long) / low (short). 0 = always on, as before.
    trk_on = False
    bec_cnt = 0
    bed_cnt = 0
    bec_done = False

    pending_signal = 0
    pending_signal_idx = -1

    # Exit reason 4: an OPPOSITE signal closes the position. Like an entry, the
    # signal is seen at bar i and acted on at the open of i+1 -- the same
    # one-bar delay, because the same information arrives at the same time.
    # Set while in a position; consumed on the next bar.
    pending_exit = False
    hr_done = False

    # A target of zero means NO TARGET, not a target at the entry price. It is
    # only reachable with exit_on_opposite, where the opposite signal is the
    # profit exit and the stop is the only bracket.
    has_target = target_pts > 0.0

    cur_day = -1
    day_trades = 0
    day_losses = 0
    for i in range(n):
        if pending_signal != 0 and se_hi_arr is not None and se_bars > 0:
            j = pending_signal_idx
            lv_hi = se_hi_arr[j]
            lv_lo = se_lo_arr[j]
            hit_l = high_arr[i] >= lv_hi
            hit_s = low_arr[i] <= lv_lo
            if i - j > se_bars:
                pending_signal = 0
            elif entry_ok[i] != 0 and (hit_l or hit_s):
                if hit_l and hit_s:
                    hit_l = (lv_hi - open_arr[i]) <= (open_arr[i] - lv_lo)
                direction = 1 if hit_l else -1
                if day_arr is not None:
                    if day_arr[i] != cur_day:
                        cur_day = day_arr[i]
                        day_trades = 0
                        day_losses = 0
                day_trades += 1
                in_position = True
                signal_idx = j
                entry_idx = i
                if direction == 1:
                    fill = max(lv_hi, open_arr[i]) + slippage
                    stop_price = lv_lo
                    stop_dist = fill - stop_price
                else:
                    fill = min(lv_lo, open_arr[i]) - slippage
                    stop_price = lv_hi
                    stop_dist = stop_price - fill
                if se_rr >= 1000.0:
                    target_dist = 1e9
                else:
                    target_dist = max(round(se_rr * stop_dist / tick_size), 1.0) * tick_size
                target_price = fill + direction * target_dist
                leg_target[0] = target_price
                leg_target[1] = target_price
                leg_open[0] = True
                leg_open[1] = n_legs == 2
                entry_price = fill
                best_price = fill
                be_done = False
                be_trig = ber_k * abs(entry_price - stop_price) if ber_k > 0.0 else be_trigger_pts
                risk0 = abs(entry_price - stop_price)
                trk_on = False
                bec_cnt = 0
                bed_cnt = 0
                bec_done = False
                hr_done = False
                pending_signal = 0
        elif pending_signal != 0 and lim_bars > 0 and lim_lo_arr is not None and lim_hi_arr is not None \
                and ha_lo_arr is not None and ha_hi_arr is not None:
            j = pending_signal_idx
            d_ = pending_signal
            lvl = lim_lo_arr[j] if d_ == 1 else lim_hi_arr[j]
            sl_ = ha_lo_arr[j] if d_ == 1 else ha_hi_arr[j]
            if i - j > lim_bars or not np.isfinite(lvl) or not np.isfinite(sl_) or (lvl - sl_) * d_ <= tick_size:
                pending_signal = 0
            else:
                if ent_stop == 1:
                    touched = (high_arr[i] >= lvl) if d_ == 1 else (low_arr[i] <= lvl)
                else:
                    touched = (low_arr[i] <= lvl) if d_ == 1 else (high_arr[i] >= lvl)
                cap_ok = True
                if day_arr is not None:
                    if day_arr[i] != cur_day:
                        cur_day = day_arr[i]
                        day_trades = 0
                        day_losses = 0
                    if (day_max_trades > 0 and day_trades >= day_max_trades) or \
                            (day_max_losses > 0 and day_losses >= day_max_losses):
                        cap_ok = False
                if touched and entry_ok[i] != 0 and cap_ok:
                    direction = d_
                    day_trades += 1
                    in_position = True
                    signal_idx = j
                    entry_idx = i
                    if direction == 1 and ent_stop == 1:
                        fill = max(np.ceil(lvl / tick_size) * tick_size, open_arr[i]) + slippage
                        stop_price = np.floor(sl_ / tick_size) * tick_size
                        stop_dist = fill - stop_price
                    elif direction == -1 and ent_stop == 1:
                        fill = min(np.floor(lvl / tick_size) * tick_size, open_arr[i]) - slippage
                        stop_price = np.ceil(sl_ / tick_size) * tick_size
                        stop_dist = stop_price - fill
                    elif direction == 1:
                        fill = min(np.floor(lvl / tick_size) * tick_size, open_arr[i]) + slippage
                        stop_price = np.floor(sl_ / tick_size) * tick_size
                        stop_dist = fill - stop_price
                    else:
                        fill = max(np.ceil(lvl / tick_size) * tick_size, open_arr[i]) - slippage
                        stop_price = np.ceil(sl_ / tick_size) * tick_size
                        stop_dist = stop_price - fill
                    if stop_dist < tick_size:
                        in_position = False
                        day_trades -= 1
                    else:
                        if ha_rr > 0.0:
                            target_dist = max(round(ha_rr * stop_dist / tick_size), 1.0) * tick_size
                        else:
                            target_dist = target_pts if target_pts > 0.0 else 1e9
                        target_price = fill + direction * target_dist
                        if tgt_hi_arr is not None:
                            tl = tgt_hi_arr[j] if direction == 1 else tgt_lo_arr[j]
                            if np.isfinite(tl):
                                tl = np.floor(tl / tick_size) * tick_size if direction == 1 else np.ceil(tl / tick_size) * tick_size
                                if (tl - fill) * direction >= tick_size:
                                    target_price = tl
                        leg_target[0] = target_price
                        leg_target[1] = target_price
                        leg_open[0] = True
                        leg_open[1] = n_legs == 2
                        entry_price = fill
                        best_price = fill
                        be_done = False
                        be_trig = ber_k * abs(entry_price - stop_price) if ber_k > 0.0 else be_trigger_pts
                        risk0 = abs(entry_price - stop_price)
                        trk_on = False
                        bec_cnt = 0
                        bed_cnt = 0
                        bec_done = False
                        hr_done = False
                    pending_signal = 0
                elif cancel_long_arr is not None and cancel_short_arr is not None and \
                        ((d_ == 1 and cancel_long_arr[i]) or (d_ == -1 and cancel_short_arr[i])):
                    pending_signal = 0
        elif pending_signal != 0:
            # SPEC 12.1: the default admits entries in every hour the
            # exchange is open. Two bars cannot hold one, and entry_ok
            # carries both: the session's LAST bar, which the flatten owns,
            # and a bar inside the 17:00-18:00 ET halt, when the exchange is
            # shut (AMENDMENTS A20 -- 49 such bars exist in the data).
            # An ATR stop has no distance until its ATR has warmed up; a
            # signal then is not taken rather than taken with no stop.
            ha_ok = True
            if ha_lo_arr is not None:
                f0 = open_arr[i] + slippage * pending_signal
                if pending_signal == 1:
                    lv = np.floor(ha_lo_arr[pending_signal_idx] / tick_size) * tick_size
                    ha_ok = f0 - lv >= tick_size
                else:
                    lv = np.ceil(ha_hi_arr[pending_signal_idx] / tick_size) * tick_size
                    ha_ok = lv - f0 >= tick_size
            if day_arr is not None:
                if day_arr[i] != cur_day:
                    cur_day = day_arr[i]
                    day_trades = 0
                    day_losses = 0
                if (day_max_trades > 0 and day_trades >= day_max_trades) or \
                        (day_max_losses > 0 and day_losses >= day_max_losses):
                    ha_ok = False
            if entry_ok[i] != 0 \
                    and np.isfinite(scale_arr[pending_signal_idx]) and ha_ok:
                day_trades += 1
                in_position = True
                direction = pending_signal
                signal_idx = pending_signal_idx
                entry_idx = i

                if entry_idx != signal_idx + 1:
                    raise ValueError("entry_idx != signal_idx + 1")

                # scale_arr: 1.0 for a stop in points (bit-identical to the
                # unscaled kernel), ATR/10 at the SIGNAL bar for an ATR stop --
                # a value fixed before the entry bar opens, so no lookahead.
                scale = scale_arr[signal_idx]
                stop_dist = stop_pts * scale
                target_dist = target_pts * scale
                target2_dist = target2_pts * scale
                # An order rests on the tick grid. A scaled distance is snapped
                # to the nearest tick, never below one; a distance in points is
                # already on it (scale 1.0), so the snap is a no-op there.
                if scale != 1.0:
                    stop_dist = max(round(stop_dist / tick_size), 1.0) * tick_size
                    target_dist = max(round(target_dist / tick_size), 1.0) * tick_size
                    target2_dist = max(round(target2_dist / tick_size), 1.0) * tick_size
                fill = open_arr[i]
                if direction == 1:
                    fill += slippage
                    stop_price = fill - stop_dist
                    target_price = fill + target_dist
                    leg_target[1] = fill + target2_dist
                else:
                    fill -= slippage
                    stop_price = fill + stop_dist
                    target_price = fill - target_dist
                    leg_target[1] = fill - target2_dist
                if ha_lo_arr is not None and cstop_cap > 0.0:
                    if direction == 1:
                        stop_price = max(np.floor(ha_lo_arr[signal_idx] / tick_size) * tick_size,
                                         fill - cstop_cap)
                        stop_dist = fill - stop_price
                    else:
                        stop_price = min(np.ceil(ha_hi_arr[signal_idx] / tick_size) * tick_size,
                                         fill + cstop_cap)
                        stop_dist = stop_price - fill
                    if ha_rr > 0.0:
                        # A66: target = ha_rr x the ACTUAL stop distance from the fill.
                        target_dist = max(round(ha_rr * stop_dist / tick_size), 1.0) * tick_size
                        target_price = fill + target_dist if direction == 1 else fill - target_dist
                elif ha_lo_arr is not None:
                    if direction == 1:
                        stop_price = np.floor(ha_lo_arr[signal_idx] / tick_size) * tick_size
                        stop_dist = fill - stop_price
                        target_dist = max(round(ha_rr * stop_dist / tick_size), 1.0) * tick_size
                        target_price = fill + target_dist
                    else:
                        stop_price = np.ceil(ha_hi_arr[signal_idx] / tick_size) * tick_size
                        stop_dist = stop_price - fill
                        target_dist = max(round(ha_rr * stop_dist / tick_size), 1.0) * tick_size
                        target_price = fill - target_dist
                if tgt_hi_arr is not None:
                    tl = tgt_hi_arr[signal_idx] if direction == 1 else tgt_lo_arr[signal_idx]
                    if np.isfinite(tl):
                        tl = np.floor(tl / tick_size) * tick_size if direction == 1 else np.ceil(tl / tick_size) * tick_size
                        if (tl - fill) * direction >= tick_size:
                            target_price = tl
                leg_target[0] = target_price
                leg_open[0] = True
                leg_open[1] = n_legs == 2

                entry_price = fill
                best_price = fill
                be_done = False
                be_trig = ber_k * abs(entry_price - stop_price) if ber_k > 0.0 else be_trigger_pts
                risk0 = abs(entry_price - stop_price)
                trk_on = False
                bec_cnt = 0
                bed_cnt = 0
                bec_done = False
                hr_done = False
            pending_signal = 0

        just_exited = False
        if in_position:
            # One decision per leg: 0 stays open, else the exit reason.
            reason = np.zeros(2, dtype=np.int8)
            price = np.zeros(2, dtype=np.float64)

            if session_end[i] != 0:
                px = open_arr[i] - slippage if direction == 1 else open_arr[i] + slippage
                for k in range(2):
                    if leg_open[k]:
                        reason[k] = 3
                        price[k] = px
            elif (pending_exit or (time_exit_bars > 0 and i - entry_idx >= time_exit_bars)
                  or (ct_bars > 0 and i - entry_idx == ct_bars
                      and (close_arr[i - 1] - entry_price) * direction <= -ct_x * risk0)) \
                    and i != entry_idx:
                # Filled at THIS bar's open, which is chronologically before
                # anything the bar's range could do, so it takes precedence
                # over a stop or target on the same bar. Session exit still
                # outranks it: SPEC 10 is not negotiable.
                px = open_arr[i] - slippage if direction == 1 else open_arr[i] + slippage
                for k in range(2):
                    if leg_open[k]:
                        reason[k] = 4
                        price[k] = px
            else:
                # SPEC 3 (A30): the entry filled at this bar's OPEN, so all of
                # the bar's range traded after the fill. The entry bar is read
                # like any other; only which extreme came first is unknown,
                # and SPEC 5 settles that against us.
                h = high_arr[i]
                l = low_arr[i]

                if direction == 1:
                    hit_stop = l <= stop_price
                else:
                    hit_stop = h >= stop_price

                # SPEC 9a (A27, A30): a stop is a market order triggered at
                # the level. A bar that OPENS beyond the level has already
                # passed it, so the order fills at that open -- never at a
                # price the bar did not trade. On the entry bar that only
                # happens when slippage exceeds the stop distance.
                stop_fill = stop_price
                if direction == 1 and open_arr[i] < stop_price:
                    stop_fill = open_arr[i]
                elif direction == -1 and open_arr[i] > stop_price:
                    stop_fill = open_arr[i]

                for k in range(2):
                    if not leg_open[k]:
                        continue
                    if k == 0:
                        leg_has_target = has_target
                    else:
                        leg_has_target = True
                    # SPEC 4a (A31): a resting limit fills only when the
                    # market trades ONE TICK THROUGH it. A touch proves a
                    # print at the level, not that this order was filled.
                    if direction == 1:
                        hit_target = leg_has_target and h >= leg_target[k] + tick_size
                    else:
                        hit_target = leg_has_target and l <= leg_target[k] - tick_size
                    # SPEC 5 (A55), per contract: a bar touching both is walked
                    # in NT8's order. tie_resolution is read here and nowhere else.
                    if hit_stop and hit_target:
                        stop_wins = tie_resolution == TIE_STOP
                        if tie_resolution == TIE_NT8:
                            # open nearer the high -> the high is visited
                            # first; the stop is on the high side for a short
                            high_first = (h - open_arr[i]) < (open_arr[i] - l)
                            stop_wins = high_first if direction == -1 else not high_first
                        if stop_wins:
                            reason[k] = 2
                            price[k] = stop_fill
                        else:
                            reason[k] = 1
                            price[k] = leg_target[k]
                    elif hit_stop:
                        reason[k] = 2
                        price[k] = stop_fill
                    elif hit_target:
                        reason[k] = 1
                        price[k] = leg_target[k]

            any_exit = False
            for k in range(2):
                if reason[k] == 0:
                    continue
                any_exit = True
                exit_price = price[k]
                if reason[k] == 2:
                    if direction == 1:
                        exit_price -= slippage
                    else:
                        exit_price += slippage

                gross_pts = (exit_price - entry_price) * direction
                pnl = (gross_pts * point_value) - commission

                out[trade_count]['signal_idx'] = signal_idx
                out[trade_count]['entry_idx'] = entry_idx
                out[trade_count]['entry_price'] = entry_price
                out[trade_count]['direction'] = direction
                out[trade_count]['stop_price'] = stop_price
                out[trade_count]['target_price'] = leg_target[k]
                out[trade_count]['exit_idx'] = i
                out[trade_count]['exit_price'] = exit_price
                out[trade_count]['exit_reason'] = reason[k]
                out[trade_count]['bars_held'] = i - entry_idx + 1
                out[trade_count]['r_multiple'] = gross_pts / stop_dist
                out[trade_count]['pnl_dollars'] = pnl

                trade_count += 1
                leg_open[k] = False
                if k == 0 and pnl < 0.0:
                    day_losses += 1

            if runner == 1 and reason[0] == 1 and leg_open[1]:
                rk = np.ceil(runner_keep * stop_dist / tick_size - 1e-9) * tick_size
                if direction == 1 and entry_price - rk > stop_price:
                    stop_price = entry_price - rk
                elif direction == -1 and entry_price + rk < stop_price:
                    stop_price = entry_price + rk
            if any_exit and not leg_open[0] and not leg_open[1]:
                in_position = False
                just_exited = True
                pending_exit = False

            # SPEC 13.4 step 2: only a bar on which NOTHING exited may tighten
            # the stop, and it tightens it for the NEXT bar. SPEC 13.5 excludes
            # the entry bar. A stop may only ever move in the favourable
            # direction. (A scale-out bar, where one contract took its target,
            # is an exit bar: the stop left for the other waits a bar.)
            if in_position and trk_k > 0.0 and not trk_on and i != entry_idx:
                fav = high_arr[i] - entry_price if direction == 1 else entry_price - low_arr[i]
                if fav >= trk_k * risk0:
                    trk_on = True
            if (in_position and not any_exit and i != entry_idx
                    and trail_long_arr is not None
                    and (trk_k <= 0.0 or trk_on)
                    and (runner == 0 or not leg_open[0])):
                lvl = trail_long_arr[i] if direction == 1 else trail_short_arr[i]
                if not np.isnan(lvl):
                    if direction == 1 and lvl > stop_price and lvl < close_arr[i]:
                        stop_price = lvl
                    elif direction == -1 and lvl < stop_price and lvl > close_arr[i]:
                        stop_price = lvl
            if (in_position and not any_exit and i != entry_idx and not hr_done
                    and hr_long_arr is not None and hr_short_arr is not None):
                if direction == 1 and hr_long_arr[i]:
                    new_stop = np.floor(((entry_price + stop_price) / 2.0) / tick_size) * tick_size
                    if new_stop > stop_price:
                        stop_price = new_stop
                    hr_done = True
                elif direction == -1 and hr_short_arr[i]:
                    new_stop = np.ceil(((entry_price + stop_price) / 2.0) / tick_size) * tick_size
                    if new_stop < stop_price:
                        stop_price = new_stop
                    hr_done = True
            if in_position and not any_exit and i != entry_idx and (
                    be_trig > 0.0 or trail_pts > 0.0 or step_trail_pts > 0.0
                    or lock_trig is not None or bec_n > 0 or bed_n > 0):
                if direction == 1:
                    if high_arr[i] > best_price:
                        best_price = high_arr[i]
                    if (be_trig > 0.0 and not be_done
                            and best_price - entry_price >= be_trig):
                        new_stop = entry_price + be_offset_pts
                        if new_stop > stop_price:
                            stop_price = new_stop
                        be_done = True
                    dist = trail_pts
                    if (step_trail_pts > 0.0
                            and best_price - entry_price >= step_trigger_pts):
                        dist = step_trail_pts
                    if dist > 0.0:
                        new_stop = best_price - dist
                        if new_stop > stop_price:
                            stop_price = new_stop
                    if (bec_n > 0 or bed_n > 0) and not bec_done:
                        bec_cnt = bec_cnt + 1 if close_arr[i] - entry_price > bec_off else 0
                        bed_cnt = bed_cnt + 1 if close_arr[i] > open_arr[i] else 0
                        if ((bec_n > 0 and bec_cnt >= bec_n)
                                or (bed_n > 0 and bed_cnt >= bed_n)):
                            if entry_price > stop_price:
                                stop_price = entry_price
                            bec_done = True
                    if lock_trig is not None:
                        for k in range(len(lock_trig)):
                            if best_price - entry_price >= lock_trig[k]:
                                new_stop = entry_price + lock_lvl[k]
                                if new_stop > stop_price:
                                    stop_price = new_stop
                else:
                    if best_price == 0.0 or low_arr[i] < best_price:
                        best_price = low_arr[i]
                    if (be_trig > 0.0 and not be_done
                            and entry_price - best_price >= be_trig):
                        new_stop = entry_price - be_offset_pts
                        if new_stop < stop_price:
                            stop_price = new_stop
                        be_done = True
                    dist = trail_pts
                    if (step_trail_pts > 0.0
                            and entry_price - best_price >= step_trigger_pts):
                        dist = step_trail_pts
                    if dist > 0.0:
                        new_stop = best_price + dist
                        if new_stop < stop_price:
                            stop_price = new_stop
                    if (bec_n > 0 or bed_n > 0) and not bec_done:
                        bec_cnt = bec_cnt + 1 if entry_price - close_arr[i] > bec_off else 0
                        bed_cnt = bed_cnt + 1 if close_arr[i] < open_arr[i] else 0
                        if ((bec_n > 0 and bec_cnt >= bec_n)
                                or (bed_n > 0 and bed_cnt >= bed_n)):
                            if entry_price < stop_price:
                                stop_price = entry_price
                            bec_done = True
                    if lock_trig is not None:
                        for k in range(len(lock_trig)):
                            if entry_price - best_price >= lock_trig[k]:
                                new_stop = entry_price - lock_lvl[k]
                                if new_stop < stop_price:
                                    stop_price = new_stop

        if not in_position and not just_exited and pending_signal == 0:
            if signal_arr[i] > 0 or (signal_arr[i] < 0 and long_only == 0):
                pending_signal = signal_arr[i]
                pending_signal_idx = i
        elif in_position and exit_on_opposite == 1 and not pending_exit:
            # An OPPOSITE signal only. A same-direction signal is still
            # ignored, as SPEC 6 has it -- otherwise a family that re-fires in
            # one direction, like donchian in a rising channel, would close
            # itself on the bar after it opened.
            if signal_arr[i] == -direction:
                pending_exit = True

    open_trade = None
    if in_position:
        open_trade = (signal_idx, entry_idx, entry_price, direction, close_arr[-1])

    return out[:trade_count], open_trade
