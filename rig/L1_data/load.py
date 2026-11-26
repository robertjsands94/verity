import hashlib

import numpy as np
import pandas as pd
import pytz

BAR = pd.Timedelta(minutes=1)

_NS_H = 3_600_000_000_000
_NS_D = 86_400_000_000_000


def _ny_nanos(index):
    """Nanoseconds since epoch of each bar's NAIVE America/New_York clock.

    `.view('int64')` on a tz-AWARE index returns UTC nanoseconds whatever the
    zone, so the naive localisation is not decoration -- without it the DST
    offset is silently zero and every derived flag is wrong on half the year.
    That was a real bug in the first version of this.
    """
    return np.asarray(
        index.tz_convert('America/New_York').tz_localize(None)
        .values.astype('datetime64[ns]').view('int64'))


_NS_M = 60_000_000_000
EARLY_CLOSE_SLACK = 30 * _NS_M


def _calendar_flags(loc):
    """`(flatten, entry_ok)` from the CME session calendar, NinjaTrader's way (A54).

    NT8 decides on a bar's CLOSE, before it can see the next bar, by asking the
    exchange calendar about the next minute -- where an order submitted now
    fills. So the engine does the same, per decision bar i (next minute opens
    at i's close, c):

    - the next minute is the session's LAST minute: an open position is
      flattened -- the order fills at the open of whatever bar comes next,
      normally the session's last bar, but the first bar after the reopen if
      that one is missing from the data (2024-03-27) -- and no entry is sent;
    - the next minute is outside every session (the halt, a weekend, a stray
      print before the Sunday open): no entry is sent;
    - otherwise an entry signalled on i may fill on i+1.

    Sessions: 18:00 ET the previous day to 17:00 ET, dated Monday-Friday.
    A session whose data stops more than EARLY_CLOSE_SLACK before 17:00 ET
    closed early (a holiday) and ends at its last bar's close. `loc` is each
    bar's OPEN on the naive New York clock; bars are one minute.
    """
    n = len(loc)
    se = np.zeros(n, dtype=np.int8)
    ok = np.zeros(n, dtype=np.int8)
    if n < 2:
        return se, ok
    close = loc + _NS_M

    def real(s):                        # session date Monday..Friday
        return (s + 3) % 7 < 5

    def begin(s):                       # 18:00 ET the day before
        return s * _NS_D - 6 * _NS_H

    def cal_end(s):                     # 17:00 ET
        return (s + 1) * _NS_D - 7 * _NS_H

    sid = (loc + 7 * _NS_H) // _NS_D
    inside = real(sid) & (loc >= begin(sid))
    sids = np.unique(sid[inside])
    if len(sids):
        # last close of each real session present in the data
        order = np.flatnonzero(inside)
        grp = np.searchsorted(sids, sid[order])
        last = np.full(len(sids), np.iinfo(np.int64).min)
        np.maximum.at(last, grp, close[order])
        e_u = np.where(last >= cal_end(sids) - EARLY_CLOSE_SLACK, cal_end(sids), last)
        # Where the DATA ends, the session is cut by the file, not the
        # exchange: it keeps its calendar end (the last bar is never a
        # session end -- SPEC 8).
        e_u[sids == sid[-1]] = cal_end(sids[sids == sid[-1]])

    nxt = (close + 7 * _NS_H) // _NS_D  # session of the next minute
    e = cal_end(nxt)
    if len(sids):
        k = np.minimum(np.searchsorted(sids, nxt), len(sids) - 1)
        e = np.where(sids[k] == nxt, e_u[k], e)
    in_next = real(nxt) & (close >= begin(nxt))
    last_min = in_next & (close + _NS_M >= e)
    send = in_next & ~last_min

    ok[1:] = send[:-1]
    first = last_min & ~np.concatenate(([False], last_min[:-1] & (nxt[1:] == nxt[:-1])))
    idx = np.flatnonzero(first) + 1
    se[idx[idx < n]] = 1
    return se, ok


def _end_flags_from_sid(sid):
    out = np.zeros(len(sid), dtype=np.int8)
    if len(sid) > 1:
        out[:-1] = (sid[1:] != sid[:-1]).astype(np.int8)
    return out


def session_flags(index):
    """`(session_end, entry_ok, halt)` for one bar index, in one pass.

    The three flag arrays share `_ny_nanos`, which is the expensive part, and
    they depend ONLY on the index -- not on the strategy, the stop, or the
    costs. Computing them separately meant `session_id` ran four times per
    segment per config: once directly, and twice more inside `entry_ok_flags`,
    for 120,790 configs over the same bars. Result is memoised on the exact
    index contents (see `_FLAG_CACHE`), so a sweep pays for it once per
    segment rather than once per run.

    The single-purpose wrappers below are kept: they are what the oracles,
    the checks and the fixtures read, and a caller who wants one array should
    not have to know that three are computed.
    """
    # Keyed on the UTC nanoseconds, which are already materialised, NOT on
    # the New York ones: `_ny_nanos` is itself the expensive call, so hashing
    # its output meant paying the whole cost before every cache hit. Measured
    # 61 ms saved per lookup by moving this one line.
    utc = index.asi8
    key = (len(utc), hashlib.blake2b(utc.tobytes(), digest_size=16).digest())
    hit = _FLAG_CACHE.get(key)
    if hit is not None:
        return hit

    loc = _ny_nanos(index)
    sid = (loc + 7 * _NS_H) // _NS_D
    se, ok = _calendar_flags(loc)
    halt = np.asarray(((loc % _NS_D) // _NS_H) == 17, dtype=np.int8)
    # A20 still holds by construction: a halt bar's signal bar closes at or
    # after 17:00 ET, whose next minute is outside every session.
    ok = np.asarray((ok == 1) & (halt == 0), dtype=np.int8)
    for a in (se, ok, halt):
        a.flags.writeable = False        # a cached array is shared, not owned

    if len(_FLAG_CACHE) >= _FLAG_CACHE_MAX:
        _FLAG_CACHE.clear()
    _FLAG_CACHE[key] = (se, ok, halt)
    return se, ok, halt


# Keyed on the index CONTENTS, not on object identity: the sweep rebuilds the
# frame per config, so identity would never hit. A 128-bit blake2b of the
# int64 nanoseconds costs ~2 ms against the 290 ms it saves, and two different
# indices colliding is not a thing that happens. Bounded because a session
# could in principle be handed arbitrarily many distinct indices; 64 covers
# 3 periods x 11 segments with room to spare.
_FLAG_CACHE = {}
_FLAG_CACHE_MAX = 64


def session_clock(index):
    """HHMM (UTC) of each bar's CLOSE, for SPEC 7 and SPEC 10.

    After load_raw the index is the bar's OPEN. The session rules have always
    been evaluated against the bar's close -- entries on a bar closing in
    [13:00, 21:00), flatten at the open of the first bar closing at or after
    21:00 -- which is what the engine did while the raw close-stamps were read
    as-is. Keeping that clock is what keeps every session-bound result
    unchanged by the stamp fix, and it keeps the flatten BEFORE the summer
    halt (21:00-22:00 UTC), where no bar opens at 21:00. AMENDMENTS A17.
    """
    close = index + BAR
    return (close.hour * 100 + close.minute).values


def session_id(index):
    """Which halt-separated session each bar belongs to (SPEC 12.2).

    CME Globex equity-index futures halt 17:00-18:00 America/New_York. A
    session therefore runs from the first bar at or after 18:00 ET to the last
    bar before 17:00 ET the next day. Adding 7 hours puts the 17:00 ET boundary
    on midnight, so the session is just the date of the shifted clock.

    The bar's OPEN is read, not its close: a bar opening 16:59 ET is the last
    one before the halt and belongs to the session it closes; a bar opening
    18:00 ET starts the next. Returns an int64 array of days, monotonic
    non-decreasing for a sorted index, which is all the kernel needs.

    CAVEAT for ANALYSIS, not for the engine. The 49 bars that open inside the
    17:00-18:00 ET halt (see `halt_flags`) map to 17:00+7h = midnight, so they
    are grouped with the session that FOLLOWS them. The engine does not care:
    A20 forbids an entry on those bars and the flatten already happened on the
    session's last bar, so nothing can be open across one. But anything that
    groups bars or trades BY SESSION inherits the quirk -- a jump from a 17:00
    print to the 18:00 reopen reads as an intra-session move rather than the
    maintenance break it is. Measured 2026-09-25: 5 of the 11 apparent
    "intra-session gaps over 25 points" in the sample were this artefact.
    Grouping analysis by session should exclude `halt_flags` bars first.

    Computed with integer arithmetic on the naive New York wall clock rather
    than through pandas' normalize/astype chain: identical output (asserted
    bit-for-bit by tests/test_session_flags_fast.py), 12.9x faster. It was
    54% of every backtest run, four times per segment, for an answer that
    depends only on the bar index.
    """
    return (_ny_nanos(index) + 7 * _NS_H) // _NS_D


def session_end_flags(index):
    """1 on the last bar of each session, 0 elsewhere (SPEC 12.2).

    This is the bar a position open into the halt is flattened at, read at its
    OPEN. It is deliberately the LAST bar of the session rather than the bar
    matching a fixed clock time: on a holiday early close there is no 16:59 ET
    bar, and a rule that waits for one carries the position across the closure.
    That is the defect AMENDMENTS A19 records -- a 2026-02-16 trade held five
    hours through the Presidents' Day close and exited at 23:00 UTC.

    It is NOT gap inference, which A9 rejected: nothing here looks at the size
    of a gap, and a missing minute inside a session does not end it. The
    session boundary comes from the exchange's own clock; this only asks which
    bar is last on the near side of it.

    The final bar of the array is never flagged. A position still open there is
    open, not closed -- the engine reports it as `open_trade` and it is not a
    result. Flagging it would manufacture an exit the data does not show.
    """
    return session_flags(index)[0]


def halt_flags(index):
    """1 on a bar that OPENS inside the 17:00-18:00 ET maintenance halt.

    SPEC 12.2 admits no entry "until the first bar at or after 18:00 ET". The
    exchange is shut for that hour, so the expectation is that no bar exists
    in it -- but 49 do, on 44 separate days, almost all stamped exactly 17:00
    (settlement and late prints). `session_id` puts them at the START of the
    next session, because +7h maps 17:00 ET to midnight, which made them
    admissible for an entry. They are not.

    Found by the NinjaTrader reconciliation, not by a test: one trade in the
    EMA 9/21 reference entered at 2026-02-04 17:00 ET. AMENDMENTS A20.

    A halt bar is otherwise inert. Nothing can be open across it -- the
    flatten already happened on the session's last bar -- so it affects
    entries only.

    Read from `session_flags`, which computes the same expression once per
    index; recomputing it here put the timezone conversion back into every
    config through Check 10.
    """
    return session_flags(index)[2]


def entry_ok_flags(index):
    """1 on a bar that may hold an ENTRY (SPEC 12.1, with 12.2's exceptions).

    The default is every bar. Two are excluded, for different reasons:
    the session's LAST bar, because the flatten owns it and a bar cannot both
    open and close a position by the session rule alone; and a bar inside the
    halt, because the exchange is shut.
    """
    return session_flags(index)[1]


def load_raw(path: str, source_tz: str, keep_contract: bool = False,
             stamp: str = 'close') -> pd.DataFrame:
    """Bars indexed by their OPEN time, UTC -- RESEARCH bars only.

    Every bar at or after `periods.FINAL_START` is dropped before this
    returns (SPEC 11.6). That is the final holdout, and nothing that loads
    through here -- the sweep, run(), a script -- can hold it. The only reader
    is `rig.final`, through `_load_all`, behind a ledger entry.
    """
    from rig.periods import research_only
    return research_only(_load_all(path, source_tz, keep_contract, stamp))


def _load_all(path: str, source_tz: str, keep_contract: bool = False,
              stamp: str = 'close') -> pd.DataFrame:
    """Every bar in the file, the final holdout included. rig/final.py only.

    `stamp` is what the FILE's timestamps mark. NQ_raw.parquet stamps each bar
    at its CLOSE -- measured, not assumed: the first bar after the CME halt is
    stamped 22:01 (summer) / 23:01 (winter) and the last before it 21:00. The
    rig treats a timestamp as the bar's open (BarSpec label='left'), so a
    close-stamped file is shifted back one bar here, once, before anything
    reads a time. Before A17 it was not, and every time-of-day filter was a
    minute late: the 15-minute candle began a bar early, admitting a ~45%
    different set of eqhl_reject signals than the true candle does.
    """
    if stamp not in ('open', 'close'):
        raise ValueError(f"stamp must be 'open' or 'close', got {stamp!r}")
    if not source_tz:
        raise ValueError("source_tz is required.")
        
    if path.endswith('.parquet'):
        df = pd.read_parquet(path)
    elif path.endswith('.csv'):
        df = pd.read_csv(path)
    else:
        raise ValueError("Unsupported file format. Use .parquet or .csv.")
        
    if 'dt' in df.columns:
        df['dt'] = pd.to_datetime(df['dt'])
        df.set_index('dt', inplace=True)
    elif not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
        
    if df.index.tz is None:
        df.index = df.index.tz_localize(source_tz).tz_convert('UTC')
    else:
        df.index = df.index.tz_convert('UTC')
        
    cols = ['open', 'high', 'low', 'close', 'volume']
    if not all(c in df.columns for c in cols):
        df.columns = [str(c).lower() for c in df.columns]
    if not all(c in df.columns for c in cols):
        raise ValueError(f"DataFrame must contain exactly {cols}")
        
    # A front-month file is concatenated contracts. The contract label is not
    # OHLCV and is not returned by default, but engine/backtest.py needs it to
    # avoid computing a signal across a roll discontinuity, so it can be asked
    # for explicitly.
    if keep_contract:
        if 'contract' not in df.columns:
            raise ValueError("keep_contract=True but the file has no 'contract' column")
        cols = cols + ['contract']

    df = df[cols].copy()
    
    for c in ['open', 'high', 'low', 'close']:
        df[c] = df[c].astype('float64')
    df['volume'] = df['volume'].astype('int64')
    
    if stamp == 'close':
        df.index = df.index - BAR

    if not df.index.is_monotonic_increasing:
        raise ValueError("Index is not monotonic increasing.")
    if df.index.has_duplicates:
        raise ValueError("Index contains duplicate timestamps.")
        
    return df

def prove_timezone(df: pd.DataFrame) -> dict:
    diffs = df.index.to_series().diff()
    daily_gaps = diffs[(diffs > pd.Timedelta(minutes=30)) & (diffs < pd.Timedelta(hours=12))]
    
    if daily_gaps.empty:
        return {'gap_hour_pre_dst': None, 'gap_hour_post_dst': None, 'shifted': False, 'n_gaps_found': 0}
        
    gap_end_times = daily_gaps.index
    locs = df.index.get_indexer(gap_end_times) - 1
    gap_start_times = df.index[locs]
    
    us_east = pytz.timezone('US/Eastern')
    def is_dst(dt):
        return dt.astimezone(us_east).dst() != pd.Timedelta(0)
    
    is_dst_flags = pd.Series([is_dst(dt) for dt in gap_start_times], index=gap_start_times)
    
    pre_dst_gaps = gap_start_times[is_dst_flags]
    post_dst_gaps = gap_start_times[~is_dst_flags]
    
    pre_dst_hour = pd.Series(pre_dst_gaps.hour).mode()[0] if not pre_dst_gaps.empty else None
    post_dst_hour = pd.Series(post_dst_gaps.hour).mode()[0] if not post_dst_gaps.empty else None
    
    shifted = False
    if pre_dst_hour is not None and post_dst_hour is not None:
        shifted = (pre_dst_hour != post_dst_hour)
        
    finding = {
        'gap_hour_pre_dst': pre_dst_hour,
        'gap_hour_post_dst': post_dst_hour,
        'shifted': shifted,
        'n_gaps_found': len(daily_gaps)
    }
    
    print("=== Timezone Verification ===")
    print(f"Pre-DST (Summer) Gap Start UTC Hour: {pre_dst_hour}")
    print(f"Post-DST (Winter) Gap Start UTC Hour: {post_dst_hour}")
    print(f"Shifted across DST: {shifted}")
    print(f"Total Maintenance Gaps Analyzed: {len(daily_gaps)}")
    if shifted:
        print("CONCLUSION: A 1-hour shift across the boundary PROVES the data's index tracks UTC (or another non-DST zone).")
    else:
        print("CONCLUSION: NO shift proves the data is already exchange-local time (tracks local DST!).")
        
    return finding
