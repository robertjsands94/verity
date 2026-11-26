"""The three-period split — SPEC 11.

This module is the ONE place the boundary dates exist. CONSTITUTION R13
makes a date literal anywhere else in the codebase a guard failure, so
there is no second copy to drift out of step with this one.

The boundaries are DECLARED, not derived. They are not percentages of
whatever frame happens to be loaded: a percentage split silently moves
when the data changes, which means two runs can report the same period
name over different bars. These dates do not move.

Half-open intervals, [start, end), UTC throughout.

Why midnight UTC: SPEC 10 flattens every position at 21:00 UTC, so no
position is ever open across 00:00. A boundary placed there therefore
cannot cut a trade in half, and no period can inherit a position opened
in the one before it.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# --- SPEC 11 boundaries. Widened to two years 2026-09-25, AMENDMENTS A23. ---
# Rationale for the original six-month split is in AMENDMENTS A5 and A11;
# A23 records why it moved.
#
# The split is the most recent TWO YEARS of the dataset, in the same 4:1:1
# shape as before: sixteen months IS, then four months each for OOS1 and OOS2.
#
# What it buys. The six-month split used 9.9% of the available bars and gave
# each holdout ONE calendar month -- and OOS1 and OOS2 were adjacent, so a
# regime spanning the boundary made them one observation wearing two hats.
# Two years uses 39.6% and gives each holdout four months.
#
# What it costs. Measured, not estimated: 3.45x the per-config engine time.
IS_START = "2024-07-29"
IS_END = "2025-11-29"        # == OOS1_START
OOS1_END = "2026-03-29"      # == OOS2_START
OOS2_END = "2026-07-29"

PERIOD_NAMES = ("IS", "OOS1", "OOS2")

# --- the FINAL holdout (SPEC 11.6, AMENDMENTS A34) ---------------------------
# Every bar at or after FINAL_START is the final holdout: [FINAL_START, +inf),
# UTC. It is the SAME instant as OOS2_END -- one literal, not two -- so the
# research data and the holdout cannot overlap or leave a gap. All of
# 2026-07-28 UTC is research.
#
# Discovery never sees these bars: `load_raw` drops them, `split` refuses a
# frame that holds them, and the one reader is rig/final.py, behind a ledger
# entry. See SPEC 11.6.
FINAL_START = OOS2_END
FINAL_NAME = "FINAL"

# --- A94: FINAL2, a window inside FINAL defined BEFORE its data exists (research/oos3_2026-10-30/A94_PROPOSAL.md) --
# [FINAL2_START, FINAL2_END) UTC = the first session open on 2026-08-02 (18:00 ET) to the 2026-10-30 close (17:00 ET).
# Read ONLY by rig.final.evaluate_final_batch for the judged members of a frozen experiment, once per config, with
# its own ledger. Research paths cannot see it: it lies after FINAL_START, which load_raw already drops.
FINAL2_START = "2026-08-02T22:00:00"
FINAL2_END = "2026-10-30T21:00:00"
FINAL2_NAME = "FINAL2"
FINAL2_WARMUP_DAYS = 90         # research bars before the window: indicator state only, never a trade


class FinalHoldoutError(RuntimeError):
    """A discovery path reached, or tried to reach, the final holdout."""


def final_start():
    return _ts(FINAL_START)


def research_only(df):
    """The bars strictly before FINAL_START. The one place that cut is made."""
    return df.iloc[:df.index.searchsorted(final_start(), 'left')]


def boundary_summary(df):
    """Machine-readable account of where `df` falls on either side."""
    fs = final_start()
    pre, post = df.index[df.index < fs], df.index[df.index >= fs]
    return {
        "timezone": "UTC",
        "rule": "research = [IS_START, FINAL_START); final = [FINAL_START, +inf)",
        "final_start": str(fs),
        "boundary_belongs_to": "final (half-open; FINAL_START is the first holdout instant)",
        "last_research_bar": str(pre[-1]) if len(pre) else None,
        "first_final_bar": str(post[0]) if len(post) else None,
        "bars": {name: int(((df.index >= bounds(name)[0]) & (df.index < bounds(name)[1])).sum())
                 for name in PERIOD_NAMES}
                | {"before_IS": int((df.index < bounds("IS")[0]).sum()),
                   FINAL_NAME: int(len(post))},
    }

PERIOD_BOUNDS = {
    "IS":   (IS_START, IS_END),
    "OOS1": (IS_END, OOS1_END),
    "OOS2": (OOS1_END, OOS2_END),
}

HOLDOUTS = ("OOS1", "OOS2")

# A92: the 2026 EPOCH (user, 2026-10-29: "new IS start 2026-01-01; the period before was quite different"). Additive:
# PERIOD_BOUNDS / split() above are unchanged. split26() returns the same {IS, OOS1, OOS2} keys over these bounds; its
# holdouts are ledgered as 'E26-OOS1' / 'E26-OOS2'. NOTE: all of it lies inside the default OOS1 / OOS2, which earlier
# hypotheses already read -- epoch results are "2026 epoch" evidence, not clean holdouts.
E26_START = "2026-01-01"
E26_IS_END = "2026-04-15"
E26_OOS1_END = "2026-06-01"
E26_BOUNDS = {"IS": (E26_START, E26_IS_END), "OOS1": (E26_IS_END, E26_OOS1_END), "OOS2": (E26_OOS1_END, OOS2_END)}
E26_HOLDOUTS = ("E26-OOS1", "E26-OOS2")
# A93: E26B (user, 2026-10-29 /goal): same epoch, IS 50% / OOS1 25% / OOS2 25% by calendar. 2026-06-07 is a Sunday, so
# no intraday trade spans the OOS1/OOS2 boundary. Reuses already-read 2026 data -- forward test before trusting it.
E26B_OOS1_END = "2026-06-07"
E26B_BOUNDS = {"IS": (E26_START, E26_IS_END), "OOS1": (E26_IS_END, E26B_OOS1_END), "OOS2": (E26B_OOS1_END, OOS2_END)}
E26B_HOLDOUTS = ("E26B-OOS1", "E26B-OOS2")

# Where the single-use holdout ledger lives (SPEC 11 clause 4).
LEDGER_PATH = Path("results/holdout_ledger.json")


class PeriodError(RuntimeError):
    """Raised when the three-period contract is violated."""


class HoldoutReuseError(PeriodError):
    """Raised when a hypothesis re-opens a holdout window it already spent.

    SPEC 11 clause 4 makes this a hard error. It is deliberately not a
    warning: a warning is a thing you scroll past, and the whole value of
    a holdout is that it is looked at once.
    """


def _ts(s):
    return pd.Timestamp(s, tz="UTC")


def bounds(period):
    if period not in PERIOD_BOUNDS:
        raise PeriodError(f"unknown period {period!r}; expected one of {PERIOD_NAMES}")
    a, b = PERIOD_BOUNDS[period]
    return _ts(a), _ts(b)


def periods_hash():
    """A hash of the split itself, for the manifest and data_hash.

    Changing a boundary changes this, which changes data_hash, which makes
    every artefact produced under the old split distinguishable from one
    produced under the new one. That is the point: a split change must not
    be able to masquerade as a re-run.
    """
    payload = json.dumps(
        {"periods": PERIOD_NAMES, "bounds": PERIOD_BOUNDS},
        sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def split(df):
    """Split a UTC-indexed frame into the three declared periods.

    Returns an ordered dict {period: frame}. Raises if any period is empty:
    a run that silently produces two periods because the third had no bars
    is exactly the failure this whole mechanism exists to prevent.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise PeriodError("split() needs a DatetimeIndex")
    if df.index.tz is None:
        raise PeriodError("split() needs a tz-aware (UTC) index")
    if len(df) and df.index.max() >= final_start():
        raise FinalHoldoutError(
            f"split() was handed {int((df.index >= final_start()).sum())} bar(s) "
            f"at or after FINAL_START {FINAL_START}. Those are the final "
            f"holdout (SPEC 11.6) and no discovery path may hold them. Load "
            f"with load_raw(), which drops them; the final holdout is read "
            f"only by rig.final.evaluate_final().")

    out = {}
    sorted_ = df.index.is_monotonic_increasing
    for name in PERIOD_NAMES:
        a, b = bounds(name)
        if sorted_:
            # Same rows as the mask below, found by binary search instead of
            # three comparisons over every bar; .copy() keeps each period its
            # own frame, as the mask's result always was.
            i, j = df.index.searchsorted(a, 'left'), df.index.searchsorted(b, 'left')
            out[name] = df.iloc[i:j].copy()
        else:
            out[name] = df.loc[(df.index >= a) & (df.index < b)]

    empty = [k for k, v in out.items() if len(v) == 0]
    if empty:
        raise PeriodError(
            f"period(s) {empty} contain no bars under the SPEC 11 split. "
            f"The frame spans {df.index[0]} -> {df.index[-1]}. A three-period "
            f"result cannot be produced from it.")
    return out


def split26(df, bounds=None):
    """A92: split a UTC-indexed frame over the 2026 epoch (E26_BOUNDS; A93: or E26B_BOUNDS). Same contract as split()."""
    bounds = E26_BOUNDS if bounds is None else bounds
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
        raise PeriodError("split26() needs a tz-aware (UTC) DatetimeIndex")
    out = {}
    for name in PERIOD_NAMES:
        a, b = (_ts(x) for x in bounds[name])
        out[name] = df.loc[(df.index >= a) & (df.index < b)].copy()
    empty = [k for k, v in out.items() if len(v) == 0]
    if empty:
        raise PeriodError(f"E26 period(s) {empty} contain no bars")
    return out


def manifest_entry(data_hash_input=""):
    """The SPEC 11 block that goes into a run manifest."""
    return {
        "spec_11_periods": {
            name: {"start": PERIOD_BOUNDS[name][0], "end": PERIOD_BOUNDS[name][1]}
            for name in PERIOD_NAMES
        },
        "spec_11_periods_hash": periods_hash(),
        "data_hash": hashlib.sha256(
            (str(data_hash_input) + periods_hash()).encode()).hexdigest()[:16],
    }


# --- single-use holdout ledger (SPEC 11 clause 4) ---------------------------

def _load_ledger(path):
    if not path.exists():
        return []
    return json.loads(path.read_text())


def open_holdout(hypothesis, period, ledger_path=None):
    """Record that `hypothesis` is opening `period`. Hard error on reuse.

    Returns the ledger entry written. IS is not ledgered — it is re-runnable
    by construction; only OOS1 and OOS2 are single-use.
    """
    path = Path(ledger_path) if ledger_path is not None else LEDGER_PATH
    if period not in HOLDOUTS + E26_HOLDOUTS + E26B_HOLDOUTS:
        raise PeriodError(f"{period!r} is not a holdout; expected one of {HOLDOUTS + E26_HOLDOUTS + E26B_HOLDOUTS}")
    if not hypothesis:
        raise PeriodError("a holdout may not be opened without a named hypothesis")

    entries = _load_ledger(path)

    for e in entries:
        if e["hypothesis"] == hypothesis and e["period"] == period:
            raise HoldoutReuseError(
                f"hypothesis {hypothesis!r} already opened {period} at {e['opened_utc']} "
                f"(periods_hash {e['periods_hash']}). SPEC 11 clause 4: a holdout is "
                f"single-use per hypothesis. This is a hard error, not a warning. "
                f"Register a new hypothesis or use the remaining window.")

    entry = {
        "hypothesis": hypothesis,
        "period": period,
        "opened_utc": datetime.now(timezone.utc).isoformat(),
        "periods_hash": periods_hash(),
        "bounds": list(E26_BOUNDS[period[4:]] if period in E26_HOLDOUTS else
                       E26B_BOUNDS[period[5:]] if period in E26B_HOLDOUTS else PERIOD_BOUNDS[period]),
    }
    entries.append(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2))
    return entry


# --- other declared calendar dates ------------------------------------------
# R13b makes periods.py the single home for date literals, so the exchange
# closure calendar lives here too rather than in a second file. These are not
# split boundaries; they are verified CME Globex equity-index closures, used by
# L1_data/validate.py to tell a real closure apart from a data gap.
#
#   Nov 28 2024 Thanksgiving  - halt 12:00 CT, reopen 17:00 CT (not a full-day closure)
#   Nov 29 2024 day after     - early close 12:00 CT, no evening reopen; next open Sun 17:00 CT
CME_CLOSURES = [
    ("Thanksgiving halt",            "2024-11-28 12:00", "2024-11-28 17:00"),
    ("Day-after-Thanksgiving close", "2024-11-29 12:00", "2024-12-01 17:00"),
]
