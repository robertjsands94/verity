import numpy as np

def _mk_say(verbose):
    def _say(msg):
        if verbose:
            print(msg)
    return _say


def run_checks(trades, equity_series, starting_cash, target_pts, stop_pts,
               open_trade, slippage, df, verbose=True, stop_managed=False,
               stop_scale=None, tick_size=None, target2_pts=0.0,
               roll_ends=(), target_free=False, flat_at=0, stop_entry_bars=0):
    # df is REQUIRED. Check 7 is the only assertion that can see the bar
    # timestamps, so a run without df silently drops it; a skippable check
    # protects nothing.
    if df is None:
        raise ValueError(
            "run_checks requires df: Check 7 (session-exit fill and timing) "
            "cannot be evaluated without the bar index, and skipping it "
            "silently would leave session exits unasserted.")

    failures = []
    _say = _mk_say(verbose)
    
    # --- Check 1: a stop exit fills at the stop, less slippage --------------
    #
    # SPEC 9 (amended 2026-09-05): a stop is a market order and pays slippage on
    # the way out, so a stopped trade realises MORE than one R. See AMENDMENTS A2.
    #
    # AMENDMENTS A14: this used to assert a stop exit realises exactly
    # -(stop_pts + slippage)/stop_pts R, which silently assumed the stop never
    # moves. Under SPEC 13 it can, so that form was true of the fixed-stop rig
    # and false of the managed-stop one.
    #
    # The invariant that holds in BOTH cases is the fill: a stop exit fills at
    # the trade's own recorded stop_price, adjusted for slippage. That is
    # checked always, and it is the stronger statement -- it pins a price, not
    # a ratio. The old R-multiple assertion is then ADDITIONALLY applied
    # whenever stop management is off, so nothing that was checked before has
    # stopped being checked.
    # AMENDMENTS A16: under an ATR stop the distance is stop_pts x the per-bar
    # scale at the SIGNAL bar, not stop_pts. `stop_scale` is None for a stop in
    # points, which makes every scale exactly 1.0 and both assertions below
    # identical to their pre-A16 form -- restated, not relaxed.
    def _scale(t):
        return 1.0 if stop_scale is None else float(stop_scale[int(t['signal_idx'])])

    def _dist(pts, t):
        sc = _scale(t)
        d = pts * sc
        if tick_size is not None and sc != 1.0:
            d = max(round(d / tick_size), 1) * tick_size
        return d

    # SPEED, NOT A RELAXATION. Each check below first asks, over whole
    # arrays, whether ANY trade could fail it. Only if one could does the
    # original per-trade loop run -- verbatim, so every failure message and
    # its order are exactly what they always were. The array test is the
    # same condition the loop tests, element for element; where it cannot be
    # (a scale that is not finite, an exit_reason that is not an integer) it
    # answers "could fail" and the loop decides.
    def _dists(pts, rows):
        """_dist over many rows at once; None where the loop must decide."""
        if stop_scale is None:
            return np.full(len(rows), float(pts))
        sc = np.asarray(stop_scale, dtype=np.float64)[
            rows['signal_idx'].astype(np.int64)]
        d = pts * sc
        snap = sc != 1.0
        if tick_size is not None and snap.any():
            if not np.isfinite(d[snap]).all():
                return None                     # round(nan) raises in the loop
            d = d.copy()
            d[snap] = np.maximum(np.round(d[snap] / tick_size), 1.0) * tick_size
        return d

    # AMENDMENTS A27 (SPEC 9a): the fill LEVEL is the stop, or the exit bar's
    # open when that bar opened beyond the stop. Still an exact price, pinned
    # per trade. The R-multiple is asserted from the NOMINAL stop (entry -/+
    # distance), independent of the recorded stop_price, and gap-adjusted the
    # same way -- on a stop that did not gap it is exactly -(d + slip)/d.
    bar_open = df['open'].values

    def _gap(level, t):
        # SPEC 9a as amended by A30: every bar, the entry bar included.
        x = int(t['exit_idx'])
        if t['direction'] == 1:
            return min(level, bar_open[x])
        return max(level, bar_open[x])

    def _fill_level(t):
        return _gap(t['stop_price'], t)

    def _expected_r(d, t):
        lvl = _gap(t['entry_price'] - t['direction'] * d, t)
        return ((lvl - t['direction'] * slippage) - t['entry_price']) \
            * t['direction'] / d

    expected_r = -(stop_pts + slippage) / stop_pts
    stop_trades = trades[trades['exit_reason'] == 2]
    may_fail = True
    d_all = _dists(stop_pts, stop_trades)
    if d_all is not None:
        sx = stop_trades['exit_idx'].astype(np.int64)
        long_ = stop_trades['direction'] == 1
        sp = stop_trades['stop_price']
        level = np.where(long_, np.minimum(sp, bar_open[sx]),
                         np.maximum(sp, bar_open[sx]))
        want = np.where(long_, level - slippage, level + slippage)
        ep, dirn = stop_trades['entry_price'], stop_trades['direction']
        nom = ep - dirn * d_all
        nom = np.where(long_, np.minimum(nom, bar_open[sx]),
                       np.maximum(nom, bar_open[sx]))
        er = ((nom - dirn * slippage) - ep) * dirn / d_all
        bad = ~np.isclose(stop_trades['exit_price'], want, atol=1e-9)
        if not stop_managed:
            bad |= np.abs(stop_trades['r_multiple'] - er) > 0.0001
        may_fail = bool(bad.any())
        if not may_fail and len(stop_trades):
            expected_r = float(er[-1])          # what the loop leaves behind
    for i, t in (enumerate(stop_trades) if may_fail else ()):
        d = _dist(stop_pts, t)
        expected_r = _expected_r(d, t)
        level = _fill_level(t)
        want_fill = (level - slippage if t['direction'] == 1
                     else level + slippage)
        if not np.isclose(t['exit_price'], want_fill, atol=1e-9):
            failures.append(
                f"Check 1 FAIL: Trade {i} (Stop Exit) filled at "
                f"{t['exit_price']}, expected {level} (its stop "
                f"{t['stop_price']}, or the bar's open if it gapped past) "
                f"-/+ slippage {slippage} = {want_fill}")
        if not stop_managed and abs(t['r_multiple'] - expected_r) > 0.0001:
            failures.append(f"Check 1 FAIL: Trade {i} (Stop Exit) has r_multiple "
                            f"{t['r_multiple']:.6f}, expected {expected_r:.6f} "
                            f"(-(stop + slippage)/stop = -({stop_pts} + {slippage})/{stop_pts} "
                            f"at the stop, or from the bar's open if it gapped past)")

    if not any(f.startswith("Check 1") for f in failures):
        if stop_managed:
            _say("[PASS] Check 1: Stop exits fill at their own stop less "
                 "slippage (stop management on, so R varies by design)")
        else:
            _say(f"[PASS] Check 1: Stop exits fill at the stop less slippage "
                 f"and realise {expected_r:.4f}R")
    
    target_trades = trades[trades['exit_reason'] == 1]
    may_fail = True
    if target_free:
        # A61: the first target's distance is a multiple of a per-trade stop
        # (the signal bar's Heikin Ashi level), not of target_pts. What still
        # holds for every target exit: it fills AT its own recorded target,
        # no better, and that target is on the correct side of entry.
        ep, tp_, xp = (target_trades['entry_price'], target_trades['target_price'],
                       target_trades['exit_price'])
        side = (tp_ - ep) * target_trades['direction']
        for i in np.flatnonzero(~np.isclose(xp, tp_, atol=1e-9) | (side <= 0)):
            failures.append(f"Check 2 FAIL: Trade {i} (Target Exit) filled at {xp[i]}, "
                            f"own target {tp_[i]} (entry {ep[i]})")
        may_fail = False
    td_all = None if target_free else _dists(target_pts, target_trades)
    td2_all = _dists(target2_pts, target_trades) if target2_pts > 0 else td_all
    if td_all is not None and td2_all is not None:
        ep = target_trades['entry_price']
        bad = np.zeros(len(target_trades), dtype=bool)
        if target2_pts > 0:
            own = np.abs(target_trades['target_price'] - ep)
            bad |= ~(np.isclose(own, td_all, atol=1e-5)
                     | np.isclose(own, td2_all, atol=1e-5))
            td_all = own
        expected_exit = np.where(target_trades['direction'] == 1,
                                 ep + td_all, ep - td_all)
        bad |= ~np.isclose(target_trades['exit_price'], expected_exit, atol=1e-5)
        may_fail = bool(bad.any())
    for i, t in (enumerate(target_trades) if may_fail and not target_free else ()):
        td = _dist(target_pts, t)
        # AMENDMENTS A18: under a scale-out a target exit belongs to one of
        # two contracts, and its own recorded target says which. It must fill
        # AT that target, and the target must sit at one of the two declared
        # distances -- so a second contract cannot hide a wrong fill.
        if target2_pts > 0:
            td2 = _dist(target2_pts, t)
            own = abs(t['target_price'] - t['entry_price'])
            if not (np.isclose(own, td, atol=1e-5) or np.isclose(own, td2, atol=1e-5)):
                failures.append(f"Check 2 FAIL: Trade {i} (Target Exit) target {t['target_price']} "
                                f"is {own} from entry, expected {td} or {td2}")
            td = own
        expected_exit = t['entry_price'] + td if t['direction'] == 1 else t['entry_price'] - td
        if not np.isclose(t['exit_price'], expected_exit, atol=1e-5):
            failures.append(f"Check 2 FAIL: Trade {i} (Target Exit) exit_price {t['exit_price']} != expected {expected_exit}")
            
    if not any(f.startswith("Check 2") for f in failures):
        _say("[PASS] Check 2: Target exits match target_pts exactly")
        
    overlap = False
    # AMENDMENTS A18: the two contracts of a scale-out share one entry and are
    # one position. Rows sharing an entry are allowed only under a scale-out and
    # at most two to an entry; a DIFFERENT entry must still start after the
    # previous position's last exit.
    last_entry, group_exit, group_n = None, -1, 0
    e_all = trades['entry_idx'].astype(np.int64)
    x_all = trades['exit_idx'].astype(np.int64)
    may_fail = False
    if len(trades) > 1:
        start = np.concatenate([[True], e_all[1:] != e_all[:-1]])
        gid = np.cumsum(start) - 1
        size = np.bincount(gid)
        gmax = np.maximum.reduceat(x_all, np.nonzero(start)[0])
        may_fail = bool((size > (2 if target2_pts > 0 else 1)).any()
                        or (e_all[start][1:] <= gmax[:-1]).any())
    for i in (range(len(trades)) if may_fail else ()):
        e, x = int(trades[i]['entry_idx']), int(trades[i]['exit_idx'])
        if e == last_entry:
            group_n += 1
            if target2_pts <= 0 or group_n > 2:
                failures.append(f"Check 3 FAIL: Trade {i} overlaps with Trade {i-1}")
                overlap = True
            group_exit = max(group_exit, x)
            continue
        if last_entry is not None and e <= group_exit:
            failures.append(f"Check 3 FAIL: Trade {i} overlaps with Trade {i-1}")
            overlap = True
        last_entry, group_exit, group_n = e, x, 1
    if not overlap:
        _say("[PASS] Check 3: No overlapping trades")
        
    total_closed_pnl = trades['pnl_dollars'].sum()
    unrealized_pnl = 0.0
    
    if open_trade is not None:
        direction = open_trade['direction']
        entry_price = open_trade['entry_price']
        current_price = open_trade['current_price']
        time_str = open_trade['time_str']
        point_value = open_trade['point_value']
        
        gross_pts = (current_price - entry_price) * direction
        unrealized_pnl = gross_pts * point_value
        
        dir_str = "Long" if direction == 1 else "Short"
        _say(f"1 open position at end of data: {dir_str} entered {time_str} @ {entry_price}, unrealized ${unrealized_pnl:.2f}")

    expected_pnl = equity_series[-1] - starting_cash
    if not np.isclose(total_closed_pnl + unrealized_pnl, expected_pnl, atol=1e-5):
        failures.append(f"Check 4 FAIL: closed_pnl ({total_closed_pnl}) + unrealized ({unrealized_pnl}) != final_equity - starting_cash ({expected_pnl})")
    else:
        _say("[PASS] Check 4: sum(closed pnl) + unrealized(open position) == final_equity - starting_cash")
        
    bad_entries = 0
    sig_all = trades['signal_idx'].astype(np.int64)
    # A77: a stop-entry order rests up to stop_entry_bars bars, so it fills on bar
    # signal+1 .. signal+N; never before signal+1, never after the order expired.
    for i, t in (enumerate(trades) if (e_all != sig_all + 1).any() else ()):
        if stop_entry_bars and t['signal_idx'] + 1 <= t['entry_idx'] <= t['signal_idx'] + stop_entry_bars:
            continue
        if t['entry_idx'] != t['signal_idx'] + 1:
            failures.append(f"Check 5 FAIL: Trade {i} entry_idx {t['entry_idx']} != signal_idx {t['signal_idx']} + 1")
            bad_entries += 1
    if bad_entries == 0:
        _say("[PASS] Check 5: entry_idx == signal_idx + 1")
        
    bad_exits = 0
    for i, t in (enumerate(trades) if (x_all < e_all).any() else ()):
        if t['exit_idx'] < t['entry_idx']:
            failures.append(f"Check 6 FAIL: Trade {i} exit_idx {t['exit_idx']} < entry_idx {t['entry_idx']}")
            bad_exits += 1
    if bad_exits == 0:
        _say("[PASS] Check 6: exit_idx >= entry_idx")
        
    ts = df.index
    open_arr = df['open'].values
    from rig.L1_data.load import session_end_flags
    # SPEC 12.2: the flatten bar is the LAST bar of a halt-separated session,
    # not a bar matching a fixed clock time. AMENDMENTS A19.
    sess_end = session_end_flags(ts)
    # SPEC 12.6 (A32): the last bar of a contract segment is a flatten bar
    # too. The caller passes those positions; a frame with no roll has none.
    session_idxs = np.union1d(np.nonzero(sess_end != 0)[0],
                              np.asarray(roll_ends, dtype=np.int64))
    if flat_at:
        # A62: the daily flat bar is a flatten bar too.
        from rig.engine.backtest import flat_flags
        session_idxs = np.union1d(session_idxs, np.nonzero(flat_flags(ts, flat_at))[0])

    bad_session = 0
    sess_rows = np.nonzero(trades['exit_reason'] == 3)[0]
    may_fail = False
    if len(sess_rows):
        pos = np.searchsorted(session_idxs, e_all[sess_rows], side='left')
        if (pos >= len(session_idxs)).any():
            may_fail = True
        else:
            xi = x_all[sess_rows]
            want = np.where(trades['direction'][sess_rows] == 1,
                            open_arr[xi] - slippage, open_arr[xi] + slippage)
            may_fail = bool((xi != session_idxs[pos]).any()
                            or (trades['exit_price'][sess_rows] != want).any())
    for i, t in (enumerate(trades) if may_fail else ()):
        if t['exit_reason'] != 3:
            continue
        entry_idx = int(t['entry_idx'])
        exit_idx = int(t['exit_idx'])
        cands = session_idxs[session_idxs >= entry_idx]
        if len(cands) == 0:
            failures.append(f"Check 7 FAIL: Trade {i} (Session Exit) has no session-end bar at/after entry_idx {entry_idx}")
            bad_session += 1
            continue
        expected_idx = int(cands[0])
        if exit_idx != expected_idx:
            failures.append(
                f"Check 7 FAIL: Trade {i} (Session Exit) exit_idx {exit_idx} ({ts[exit_idx]}) "
                f"!= first session-end bar after entry, which is {expected_idx} ({ts[expected_idx]})")
            bad_session += 1
            continue
        # SPEC 9 (amended 2026-09-05): a session exit is a market order and
        # pays slippage - long fills at open - slippage, short at open + slippage.
        expected_fill = (open_arr[exit_idx] - slippage if t['direction'] == 1
                         else open_arr[exit_idx] + slippage)
        if t['exit_price'] != expected_fill:
            failures.append(
                f"Check 7 FAIL: Trade {i} (Session Exit) exit_price {t['exit_price']} "
                f"!= open of bar {exit_idx} ({ts[exit_idx]}) adjusted for slippage "
                f"({open_arr[exit_idx]} -/+ {slippage}) = {expected_fill}")
            bad_session += 1
    if bad_session == 0:
        _say("[PASS] Check 7: Session exits fill at the slippage-adjusted open of the first session-end bar after entry")

    # 4 = closed by an OPPOSITE signal (exit_on_opposite). Added when the exit
    # was added, not widened to make something pass: the set is every exit the
    # kernel can produce, and it is still CLOSED -- an unknown code is still a
    # failure. tests/test_guard_fires.py plants a reason 5 and asserts this
    # still bites.
    valid_reasons = (1, 2, 3, 4)
    bad_reason = 0
    reasons = np.asarray(trades['exit_reason'])
    may_fail = not (reasons.dtype.kind in 'iu'
                    and np.isin(reasons, valid_reasons).all())
    for i, t in (enumerate(trades) if may_fail else ()):
        r = t['exit_reason']
        if r is None or (isinstance(r, float) and np.isnan(r)) or int(r) not in valid_reasons:
            failures.append(
                f"Check 8 FAIL: Trade {i} has exit_reason {r!r} "
                f"(not stop/target/session/opposite-signal)")
            bad_reason += 1
    if bad_reason == 0:
        _say("[PASS] Check 8: All exit_reason values are "
             "stop/target/session/opposite-signal")

    # Check 10. SPEC 12.2: no entry is admitted until the first bar at or
    # after 18:00 ET. Added by AMENDMENTS A20, because nothing asserted it and
    # nothing caught the 49 bars that are stamped inside the halt itself -- a
    # NinjaTrader reconciliation did, on one trade out of 2,215. A check that
    # reads the ENTRY BAR'S CLOCK is the only thing that sees this; the exit
    # reasons, the P&L and the oracles all agreed, because both engines were
    # making the same mistake from the same flag array.
    #
    # Numbered 10, not 9. NINE IS RETIRED: it was A7's tie-sensitivity gate,
    # withdrawn by A12 when SPEC 5a made the tie policy rather than a
    # parameter. `tests/test_tie_policy.py` greps this function for that
    # number and fails if it comes back, so reusing it would have silenced a
    # live guard. The number stays spent; the suite runs 1-8 and 10.
    from rig.L1_data.load import halt_flags
    in_halt = halt_flags(ts)
    bad_halt = 0
    for i, t in enumerate(trades):
        e = int(t['entry_idx'])
        if in_halt[e]:
            failures.append(
                f"Check 10 FAIL: Trade {i} entered on bar {e} ({ts[e]}), which "
                f"opens inside the 17:00-18:00 ET maintenance halt")
            bad_halt += 1
    if bad_halt == 0:
        _say("[PASS] Check 10: No entry falls inside the 17:00-18:00 ET halt")

    if failures:
        for f in failures:
            _say(f)
        return False, failures
    return True, []
