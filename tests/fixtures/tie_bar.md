# tie_bar.md — one tied bar, computed by hand

**These numbers did not come out of the engine.** They were computed by
arithmetic from SPEC.md, for a five-bar series written so that exactly one bar
is a SPEC 5 tie.

A tie is a bar on which the stop AND the target are both touched. 1-minute OHLC
cannot say which came first, and SPEC 5 settles it as **policy**: since A55 the
bar is walked in NinjaTrader 8's Standard fill order (open, then the extreme
nearer the open, then the other). Here the low is 32 points from the open and
the high 103, so the stop is reached first and the tie is a LOSS. It is not a
parameter and there is no run that resolves it the other way.

Both rows are kept in the TRADES table below anyway. The `stop` row is what the
engine must produce; the `target` row is the arithmetic of the outcome SPEC 5
refuses, and it is what makes the `stop` row a real claim rather than a
tautology — `tests/test_tie_fixture.py` asserts the engine produces the first
and not the second.

`tests/test_tie_fixture.py` parses **this file**. The markdown is the
authority; the test has no numbers of its own.

---

## Parameters

<!-- BEGIN PARAMS -->

| name | value |
|---|---|
| stop_pts | 25.00 |
| target_pts | 100.00 |
| point_value | 20.00 |
| commission | 5.00 |
| slippage | 0.25 |

<!-- END PARAMS -->

`point_value` is NQ's, read from `symbology.yaml` at test time (CONSTITUTION
R1c); the test asserts the two agree.

Derived once (SPEC 2, 9):

- long entry fill = `open + 0.25` = `20000.00 + 0.25` = **20000.25**
- stop level  = `entry - 25`  = **19975.25**
- target level = `entry + 100` = **20100.25**
- long stop fill = `stop - 0.25` = **19975.00**  (SPEC 9: stops pay slippage)
- long target fill = `target` = **20100.25**      (SPEC 9: targets never do)

## Bars

Bar 1 is the entry bar, so SPEC 3 evaluates its CLOSE only: 20002.00 sits
between the stop and the target, so no exit there. Bar 2 is not the entry bar,
so its full high/low apply — and both levels are inside its range:

    low  19970.00 <= 19975.25 (stop)    AND    high 20105.00 >= 20100.25 (target)

That is the tie, and it is the only one in the series.

<!-- BEGIN BARS -->

| idx | timestamp | open | high | low | close | signal |
|---|---|---|---|---|---|---|
| 0 | 2026-01-06 15:00 | 20000.00 | 20001.00 | 19999.00 | 20000.50 | 1 |
| 1 | 2026-01-06 15:01 | 20000.00 | 20003.00 | 19999.00 | 20002.00 | 0 |
| 2 | 2026-01-06 15:02 | 20002.00 | 20105.00 | 19970.00 | 20050.00 | 0 |
| 3 | 2026-01-06 15:03 | 20050.00 | 20051.00 | 20049.00 | 20050.00 | 0 |
| 4 | 2026-01-06 15:04 | 20050.00 | 20051.00 | 20049.00 | 20050.00 | 0 |

<!-- END BARS -->

## Outcome

One trade. The entry is the same under either arithmetic; only the exit differs.

**`stop` — SPEC 5, and what the engine produces:**

    exit_price = 19975.00
    gross_pts  = (19975.00 - 20000.25) * 1     = -25.25
    r_multiple = -25.25 / 25                   = -1.01
    pnl        = -25.25 * 20.00 - 5.00         = -510.00

**`target` — the outcome SPEC 5 refuses. Hand arithmetic only:**

    exit_price = 20100.25
    gross_pts  = (20100.25 - 20000.25) * 1     = 100.00
    r_multiple = 100.00 / 25                   = 4.00
    pnl        = 100.00 * 20.00 - 5.00         = 1995.00

<!-- BEGIN TRADES -->

| resolution | signal_idx | entry_idx | entry_price | exit_idx | exit_price | exit_reason | direction | r_multiple | pnl_dollars |
|---|---|---|---|---|---|---|---|---|---|
| stop | 0 | 1 | 20000.25 | 2 | 19975.00 | 2 | 1 | -1.01 | -510.00 |
| target | 0 | 1 | 20000.25 | 2 | 20100.25 | 1 | 1 | 4.00 | 1995.00 |

<!-- END TRADES -->

## The sensitivity metrics that follow from it

<!-- BEGIN SENSITIVITY -->

| name | value |
|---|---|
| tie_count | 1.00 |
| net_stop | -510.00 |
| net_target | 1995.00 |
| tie_delta | 2505.00 |
| tie_fragility | 4.9117647058823529 |
| verdict_flips | 1.00 |

<!-- END SENSITIVITY -->

`net_stop` is the P&L SPEC 5 produces and the only one the engine reports.
`net_target`, `tie_delta` and the rest are retained as the hand arithmetic of
what the forbidden resolution would have been worth on this one trade: -510.00
against +1995.00, a $2,505 swing on a single bar. That is the size of the
assumption SPEC 5 makes, which is worth knowing even though — because — the
rig does not offer the other side of it.

Of the SENSITIVITY table only `tie_count` is an engine-reported quantity. The
rest are hand figures kept for context; no code computes them.

**On the swing size.** At NQ's `point_value` of 20.00 the gross swing on this
single tied bar is 125 points = **$2,500**, and $2,505 once the stop's slippage
is counted. A $625 figure corresponds to $5 per point, which is the micro
contract, not the NQ contract this repo trades.
