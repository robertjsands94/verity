> **Read [CLAUDE.md](CLAUDE.md) first** — how to change this repo, and the rules that must not be weakened.

1. What a signal is and which bar it is computed on.
A signal indicates an intention to enter a trade, represented as a direction (long or short). It is evaluated and generated on a specific bar, referred to as the signal bar, using the data available up to and including that bar.

2. Which bar the entry fills on and at what price.
The entry always fills on the bar immediately following the signal bar. The fill price is the open price of this entry bar, adjusted for slippage. Slippage worsens the fill price by being added to the open price for long entries, and subtracted from the open price for short entries.

3. When the stop and target become live, and the exact rule for the ENTRY BAR specifically.
The stop and target levels become live immediately upon entry, starting from the entry bar itself.
**Amended 2026-09-28 (AMENDMENTS A30).** The entry fills at the entry bar's OPEN, which is that bar's first print. Everything in the bar's high-low range therefore traded AFTER the fill, so the entry bar is evaluated exactly like any later bar: by its full high and low. What OHLC cannot establish is the ORDER of the high and the low inside the bar; where both levels were reached, SPEC 5 decides it as a stop. No intrabar path is assumed beyond that.
~~Superseded: on the entry bar a stop or target counted as hit only if the bar's CLOSE was beyond it.~~ That rule treated a level reached after the fill as unreached. It was optimistic, because stops are nearer the open than targets: measured on IS, ema_cross 9/21 sl10/tp25 had 8.1% of trades survive a stop they had reached.

4. Comparison operators for a stop hit and a target hit.
- For a long position, a stop is hit if the evaluated price is less than or equal to (<=) the stop price, and a target is hit if the evaluated price is greater than or equal to (>=) the target price.
- For a short position, a stop is hit if the evaluated price is greater than or equal to (>=) the stop price, and a target is hit if the evaluated price is less than or equal to (<=) the target price.
(The "evaluated price" is the bar's high or low, on the entry bar and every bar after it -- A30.)

4a. A target fills one tick THROUGH its level (2026-09-28, AMENDMENTS A31).
A target is a resting limit order. A bar whose extreme only TOUCHES the limit shows a print at that price, not that this order -- behind the queue already resting there -- was filled. The target therefore counts as hit only when the market trades at least one tick beyond it: `high >= target + tick` for a long, `low <= target - tick` for a short. The fill is still exactly the limit price, never better, and pays no slippage (item 9). A bar that GAPS through the target fills at the target, not at the better open. The stop is unchanged: a stop is a market order and triggers at the touch.

5. Same-bar tie precedence.
If both the stop and target are evaluated as hit on the exact same bar, the bar is walked the way NinjaTrader 8's Standard fill resolution walks it: open, then the extreme NEARER the open, then the other (strictly nearer: a bar whose open is equidistant goes low first). The level on the side reached first fills, at its usual price (a stop at its level or a gapped open, a target at its limit). **Amended 2026-09-30, AMENDMENTS A55;** previously a tie was always a stop.
~~A tie is a loss, always.~~

**5a. This is policy, not a parameter (amended 2026-09-08; the policy itself replaced by A55).** 1-minute OHLC cannot show which level was touched first. The rig makes ONE assumption -- NT8's, because the engine is reconciled against NT8 -- and lives with it. It is not configurable: there is no `tie_resolution` argument, no counterfactual run against the other side, no fragility metric, and no check that gates a config on tie sensitivity. Adding any of those back would re-open a question this clause closes, and would let a config be described by an outcome the rig does not model.

What remains is `tie_count`: the number of exits the rule decided, reported per period as a diagnostic. Nothing branches on it. A config with many ties is not thereby suspect — it is a config whose exits the pessimistic assumption touched more often, which a reader may want to know.

6. What happens to a signal that fires while a position is open.
Any signal that fires while a position is currently open, or on the exact same bar that a position is closed, is ignored. A new signal is only registered if there is no open position and no position was just exited on that bar.

7. The session filter: SUPERSEDED BY ITEM 12 (2026-09-24, AMENDMENTS A19).
~~The allowed daily session window is HALF-OPEN: an entry is admitted if and only if 13:00 <= t < 21:00 UTC.~~ There is no entry window. SPEC 12.1 admits an entry on every bar the exchange is open; the one inadmissible bar is the session's last (12.2), and the reason is the one this item always gave -- a bar cannot both open a position and flatten it by the session rule alone. Kept here rather than deleted because every artefact produced before 2026-09-24 was produced under it, and a reader of those numbers needs to be able to find out what they meant.

8. What happens to a position still open when data ends.
If a position is still open when the dataset ends, it is not recorded as a closed trade. Instead, it is preserved and returned separately as an open position, with its current price marked to the close price of the final bar in the data.

9. How commission and slippage are applied.
- Slippage is applied as a fixed point penalty, always worsening the price, to EVERY fill that crosses the spread. Those are exactly three: the ENTRY fill, a STOP exit, and a SESSION exit. All three are market orders, so all three pay slippage.
- Slippage is NOT applied to a TARGET exit. A target is a resting limit order: it is filled at the limit price or not at all, and never worse.
- Direction of the penalty: a long entry fills at open + slippage, a short entry at open - slippage. A long stop or session exit fills at the level - slippage, a short stop or session exit at the level + slippage.
- Commission is a fixed dollar cost that is subtracted directly from the total gross dollar profit (or added to the loss) of a trade after it is closed.
- r_multiple is measured GROSS of commission. It is defined as points moved divided by stop_pts: `r_multiple = (exit_price - entry_price) * direction / stop_pts`. Slippage is therefore inside r_multiple, because slippage moves the fill prices themselves; commission is NOT, because it is a flat dollar charge and not a price. Commission appears only in pnl_dollars. This is stated so that Check 1's blindness to commission is a declared property of the definition and not an accident of the implementation.
- Consequence, stated so it is not mistaken for a defect: because a stop exit pays slippage on the way out, a stopped trade loses MORE than one R. Its realised r_multiple is -(stop_pts + slippage) / stop_pts, not -1.0. Only at zero slippage is a stop exactly -1.0R.

9a. The stop's fill LEVEL (2026-09-27, AMENDMENTS A27).
- A stop is a market order triggered at the stop price. On any bar after the entry bar, if the bar OPENS beyond the stop (below it for a long, above it for a short), the price has already passed the stop and the order fills at that OPEN, not at the stop. The level is `min(stop, open)` for a long and `max(stop, open)` for a short; slippage is then applied to that level as in item 9.
- ~~The entry bar is exempt.~~ Amended by A30: the rule applies to the entry bar too. Ordinarily it is a no-op there, because the stop sits beyond the open by stop_pts minus the entry slippage. It bites only when slippage exceeds the stop distance (possible with an ATR stop snapped to one tick), when the stop is already through the market at the open and fills there rather than at a price better than the market.
- The recorded `stop_price` is still the stop level. Tie detection (item 5) reads the level and is unchanged.
- A stop that gaps therefore realises worse than -(stop_pts + slippage) / stop_pts. This is the only change: no probabilistic fill rate is modelled, because none can be measured from 1-minute bars.

## 10. SESSION EXIT — SUPERSEDED BY ITEM 12 (2026-09-24, AMENDMENTS A19)
~~A position still open at 21:00 UTC is flattened at the OPEN of the first bar whose close time is at or after 21:00.~~ Replaced by 12.2, which flattens at the OPEN of the LAST BAR OF THE SESSION. On an ordinary EDT day those are the same bar, because 17:00 ET is 21:00 UTC. They differ in two places, and both are why the rule moved: under EST, 17:00 ET is 22:00 UTC, so the old rule flattened an hour before the exchange halted; and on a holiday early close there is no bar near the usual hour at all, so the old rule found no flatten bar until the session had REOPENED -- on 2026-02-16 it carried a position five hours through the Presidents' Day close and exited it at 23:00 UTC. Kept here rather than deleted for the same reason as item 7.

## 11. THE THREE-PERIOD SPLIT
Every backtest, sweep and chart is produced over three declared periods and never over a single undivided series.

**11.1 The periods.** The boundaries are DECLARED DATES, fixed before any run, and are not percentages computed from whatever data happens to be loaded. A percentage split moves when the data changes, which lets two runs report the same period name over different bars. Intervals are half-open, `[start, end)`, UTC:

| Period | Start (inclusive) | End (exclusive) |
|---|---|---|
| IS | 2026-01-29 00:00 | 2026-05-29 00:00 |
| OOS1 | 2026-05-29 00:00 | 2026-06-29 00:00 |
| OOS2 | 2026-06-29 00:00 | 2026-07-29 00:00 |

The boundaries sit at 00:00 UTC because item 10 flattens every position at 21:00 UTC. No position is ever open across midnight, so a boundary there cannot cut a trade in half and no period can inherit a position opened in the one before it.

The split covers the most recent six months of the dataset: four months IS, one month OOS1, one month OOS2 (amended 2026-09-08, AMENDMENTS A11). Earlier data is retained but is outside the split and no result may be produced over it.

**11.2 One definition, one module.** The three dates are declared constants in `periods.py` and nowhere else. A date literal anywhere else in the codebase is a CONSTITUTION R13 violation. The split is identical across every strategy and every sweep; there is no per-strategy, per-prereg or per-fold window.

**11.3 All three or none.** `engine.backtest.run_backtest` returns a result for all three periods or raises. It takes no period argument. There is no flag, no quick mode and no single-period variant, and no code path outside `engine/backtest.py` may call the raw simulator. `BacktestResult.blended()` exists only to raise: the engine will not hand out an undifferentiated total, so a caller cannot obtain one by accident.

**11.3a Reporting an aggregate (amended 2026-09-08, AMENDMENTS A8).** A presentation layer MAY show an aggregate over the three periods, subject to all four of: it is labelled **ALL**, never "total" or "overall"; the three periods remain visible beside it; it is derived only from quantities that legitimately aggregate — counts and sums, ratios of sums, or a statistic computed on the **chained** equity path (the three periods laid end to end, each continuing from the last), never an average of three per-period statistics; and it carries the in-sample warning, because IS is 975 of the 1,436 trading days and an ALL figure is therefore roughly two-thirds in-sample and is not a holdout result.

Average win, average loss, expectancy and profit factor ARE ratios of sums — total win dollars over the win count, net over trades, gross profit over gross loss — and are therefore reportable on an ALL row. What is forbidden is averaging the three per-period figures, which is a different and wrong number. **Max consecutive losses** is reportable on ALL only when computed on the **chained trade sequence** — the three periods' trades laid end to end in time order — because a losing streak can run across a period boundary. `max(IS, OOS1, OOS2)` is not an acceptable substitute: it understates the streak whenever one spans a boundary.

**11.4 The holdouts are single-use per hypothesis.** OOS1 and OOS2 may each be opened once per hypothesis. The manifest records which hypothesis opened which window and when, in `results/holdout_ledger.json`, together with the periods hash in force at the time. A second run of the same window for the same hypothesis is a **hard error** (`HoldoutReuseError`), not a warning — a warning is a thing that gets scrolled past, and a holdout looked at twice is not a holdout. IS is not ledgered; it is re-runnable by construction.

**11.5 The split is hashed.** `periods_hash()` is the SHA-256 (first 16 hex) of the declared period names and bounds, and is folded into `data_hash`, which is written into the manifest and into every results row. Moving a boundary changes both hashes, so an artefact produced under one split is mechanically distinguishable from one produced under another and a split change cannot masquerade as a re-run.

**11.6 The final holdout (2026-09-28, AMENDMENTS A34).** Every bar at or after `FINAL_START` -- the same instant as `OOS2_END`, 2026-07-29 00:00 UTC, one constant in `periods.py` -- is the FINAL holdout: `[FINAL_START, +inf)`, half-open, UTC. All of 2026-07-28 UTC is research. OOS1 and OOS2 are spent research data; this window is the one no search has touched, and the code, not discipline, keeps it that way:
- `load_raw` drops every final bar before it returns, and `split` raises `FinalHoldoutError` on a frame that holds one. No discovery path -- a sweep, `run()`, a script -- can have the bars in memory.
- `run(open_holdout='FINAL')` refuses and points to the one reader, `rig.final.evaluate_final`.
- `evaluate_final` takes ONE `Strategy` (a list or grid is a `TypeError`), refuses a configuration already evaluated, refuses more than `MAX_EVALUATIONS` evaluations of the window in total, refuses uncommitted tracked code, and requires the hypothesis, the reason, the researcher and the number of configurations tried before this one. It writes the ledger entry (`ledgers/final_holdout.json`, tracked in git) BEFORE simulating, and the simulation needs the Receipt that write returns.
- The simulation is the same `_period_result` the research periods run.
- `tests/test_final_holdout.py` proves it: a sweep given a file with a wildly profitable final window produces byte-identical rows and curves to one without it, and a source tripwire fails if any sweep-side module names the final-holdout API.

## 12. THE SESSION MODEL
**Status: IMPLEMENTED 2026-09-24 (AMENDMENTS A19).** Items 7 and 10 are superseded. Registered 2026-09-08 as A9; built, with the oracles, the hand fixture and the golden baseline moved with it, as A19.

**12.1 The default is around the clock.** The default run admits entries in every hour the exchange is open — approximately 23 hours per day — and applies **no** session filter. A restricted window is an overlay a hypothesis opts into, never the default. The default timeframe is 1-minute bars.

**12.2 The maintenance halt.** CME Globex equity-index futures halt daily from **17:00 to 18:00 America/New_York**. A position open at 17:00 ET is flattened at the open of the last bar before the halt, with `exit_reason` `session`; no entry is admitted until the first bar at or after 18:00 ET. The engine is flat across the halt and only across the halt.

**The flatten bar is the session's LAST bar, not a bar matching a clock time.** Sessions are cut by the exchange's 17:00 ET boundary: adding 7 hours to a bar's OPEN in ET puts that boundary on midnight, so a session is a date and its last bar is the one whose successor has a different date. This is what makes the rule survive a holiday early close, where no bar exists at the usual hour and a clock-matching rule carries the position across the closure instead of flattening it.

It is **not** gap inference, which A9 rejected and still rejects: nothing measures the size of a gap, and a missing minute inside a session does not end it. The boundary is the exchange's; the data only says which bar is last on the near side of it.

**The last bar of the data is never a session end.** A position still open there is open, not closed (item 8). Flagging it would manufacture an exit the data does not show.

**Two bars cannot hold an entry**, and they are the only restrictions on 12.1.

The first is the **session-end bar**, which is item 7's old reasoning applied to the new boundary: a trade entered and closed on one bar by the session rule alone is an artefact of two bounds meeting, not a trade the strategy took.

The second is a bar that OPENS **inside the halt**, 17:00 <= t < 18:00 ET. The clause above says no entry is admitted until the first bar at or after 18:00 ET, and the exchange being shut is meant to make that automatic -- but the data contains **49 such bars, on 44 separate days**, almost all stamped exactly 17:00, which are settlement and late prints rather than a tradable market. Because the session boundary maps 17:00 ET to the start of the next session, they were admissible when SPEC 12 first landed, and one trade in the EMA 9/21 reference entered on one (2026-02-04 17:00 ET). Added 2026-09-25, AMENDMENTS A20. **Check 10** asserts it (9 is a retired number, see A12), reading the entry bar's own clock -- no other check can see it, because the engine and both oracles agreed throughout while all three read the same flag.

**12.2a Decided as NinjaTrader decides (2026-09-30, AMENDMENTS A54).** The rules above are applied the way a live platform must apply them: on each bar's close, about the NEXT minute, from the exchange calendar (sessions 18:00-17:00 ET dated Monday-Friday; an early close ends at the session's last bar). A flatten is sent on the first bar whose next minute is the session's last and fills at the open of whatever bar comes next. An entry is sent only if the next minute is inside a session and not its last; a signal on a session's last bar, or on a print outside every session, sends nothing and is not carried to the reopen.

**12.3 The clock.** The halt is an exchange event on the New York clock, so 12.2 is defined in **America/New_York** and moves with US daylight saving. A fixed UTC window would be wrong for half the year: during EDT the real halt is 21:00–22:00 UTC, not 22:00–23:00. The rig therefore carries two clocks deliberately — **UTC** for the declared period boundaries of SPEC 11, which are hashed and must not move, and **America/New_York** for the intraday session rule. Neither is a default the other can be mistaken for; every stored timestamp remains UTC.

**12.4 Consequence: positions may span midnight.** Under item 10 every position is flattened daily at 21:00 UTC, which is why no position is ever open across 00:00 and why the SPEC 11 boundaries can sit at midnight safely. Under 12.2 a position opened after 18:00 ET may still be open the next morning. Two things follow and must be handled when 12 is implemented: a SPEC 11 period boundary can cut an open position, and a trade's entry date and exit date may differ, so per-day and per-weekday attribution must state which end it uses.

**12.6 Contract rolls (2026-09-28, AMENDMENTS A32).** The raw series is concatenated front-month contracts and a position may not span a roll: the next contract's prices are a different instrument, hundreds of points away. The LAST BAR of every contract segment except the period's final one is therefore a flatten bar exactly like the session's last bar in 12.2 -- a position open there closes at that bar's OPEN with `exit_reason` `session`, paying slippage, and the bar admits no entry. Previously such a position was silently discarded: it was neither a closed trade nor reported as open. The period's own final bar is still governed by item 8.

**12.5 Overlays.** A hypothesis may narrow the default window by declaring one or more overlays in its prereg: **RTH** (09:30–16:00 ET), a named **session** (SPEC-defined ranges in ET), an **hour** set, or an explicit **timeblock** list (arbitrary ET ranges, e.g. `09:31–10:30`). Overlays restrict which bars may hold an ENTRY; they never change exit handling, which stays governed by 12.2. An overlay is part of the pre-registration and is recorded in the results schema, so a run's window is always recoverable from its output rather than inferred.

## 13. STOP MANAGEMENT — BREAKEVEN AND TRAILING (added 2026-09-09, AMENDMENTS A13)

**13.1 The default is a fixed stop.** With `be_trigger_pts = 0` and
`trail_pts = 0` the stop never moves and the engine behaves exactly as items
1-12 describe. Both are off unless a run asks for them.

**13.2 Breakeven.** When `be_trigger_pts > 0` and the trade's favourable
excursion reaches that many points, the stop moves once to
`entry + be_offset_pts` for a long (`entry - be_offset_pts` for a short) and
never moves again on that trade. A breakeven stop may only ever move the stop
TOWARDS the entry, never away from it.

**13.3 Trailing.** When `trail_pts > 0` the stop follows the best price seen so
far at that distance: for a long, `max(best_high) - trail_pts`. It ratchets —
it may only move in the favourable direction, never back.

**13.4 The stop for bar i is computed from bars strictly before i.** This is
the clause that matters, and it is why no intrabar path question arises.

A bar's high and its low both happen; 1-minute OHLC cannot say in which order.
So a rule that let bar i's own high tighten the stop that bar i's own low is
then tested against would be deciding an unverifiable ordering — the same
question SPEC 5 refuses to guess at. Instead:

  1. the exit test at bar i uses the stop as it stood after bar i-1;
  2. only if no exit occurred does bar i's extreme update the stop for i+1.

This is the pessimistic reading and it is unambiguous. A bar that reaches the
breakeven trigger AND the original stop is a LOSS at the original stop, because
the stop was still at its original level when that bar was evaluated. Where the data
cannot settle the order, the outcome is scored against us. (A same-bar stop and
target tie is the one exception: since A55 it follows NT8's fill order, SPEC 5.)

**13.5 The entry bar cannot move the stop.** Stop management begins from the
bar after entry. Since A30 the entry bar's high and low are evaluated for the
EXIT, and are known to be post-fill; they are still not used to tighten the
stop. That is the conservative choice, and it is kept as it was: changing it
would move numbers for a reason nobody asked about.

**13.6 Interaction with the target and the session.** Precedence is unchanged:
session exit (SPEC 10) first, then stop, then target (SPEC 5). A trailing stop
is still a stop and still pays slippage on exit (SPEC 9); a target exit does
not. A trade may exit at a trailed or breakeven stop for a POSITIVE P&L, which
is the only way a stop exit can be profitable.
