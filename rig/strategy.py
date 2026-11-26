"""What a run is, as one object.

Today a run is described across three places -- the strategy file, a prereg
markdown, and the arguments handed to `run_backtest`. `Strategy` is the one
object that carries all of it, so a user script states a run once and `run()`
needs nothing else.

The one thing this deliberately does NOT make easier is costs. CONSTITUTION R7
gives commission and slippage no defaults anywhere, and that survives here: a
Strategy cannot be built without naming a cost model, and there is no profile
called 'default'. What the named profiles remove is the need to remember that
NQ is $5 round-turn and a 0.25 tick -- not the need to choose.
"""

import copy
from dataclasses import dataclass
from typing import Any, Callable, Union

import numpy as np
import pandas as pd
import yaml

from rig.paths import SYMBOLOGY


_BOOK = {}


class StrategyError(ValueError):
    """Raised when a Strategy is not runnable as declared."""


def _symbology(instrument):
    # Parsed once per file CONTENT, not per call: every Strategy property read
    # it again, several times per config, ~5 ms a parse. Keyed on the text, so
    # an edited file is re-read; a deep copy, so no caller can alter the cache.
    text = SYMBOLOGY.read_text()
    if text not in _BOOK:
        _BOOK.clear()
        _BOOK[text] = yaml.safe_load(text)
    book = copy.deepcopy(_BOOK[text])
    if instrument not in book:
        raise StrategyError(
            f"{instrument!r} is not in symbology.yaml (have: {sorted(book)}). "
            f"R1c: contract facts live there and nowhere else.")
    return book[instrument]


class PrecomputedSignals:
    """A signal array, presented as the callable the engine expects.

    `run_backtest` asks for signals one contract SEGMENT at a time. A bare
    numpy array cannot answer that -- it has no idea which bars it covers -- so
    a Series indexed by timestamp is the honest form and is looked up by index.
    A plain array is accepted too and is taken to be aligned to the frame it
    will be asked about, position for position; it is length-checked on every
    call, so a misaligned array fails loudly rather than silently shifting the
    signals against the bars.
    """

    def __init__(self, signals):
        if isinstance(signals, pd.Series):
            self._series = signals.astype(np.int8)
            self._array = None
        else:
            self._series = None
            self._array = np.asarray(signals, dtype=np.int8)
        bad = set(np.unique(
            self._series.values if self._series is not None else self._array)) - {-1, 0, 1}
        if bad:
            raise StrategyError(
                f"precomputed signals must be -1, 0 or 1; found {sorted(bad)}")

    def __call__(self, frame):
        if self._series is not None:
            got = self._series.reindex(frame.index)
            if got.isna().any():
                missing = int(got.isna().sum())
                raise StrategyError(
                    f"precomputed signals cover {len(got) - missing} of this "
                    f"segment's {len(frame)} bars. A signal Series must be "
                    f"indexed by the same timestamps the run walks.")
            return got.values.astype(np.int8)
        if len(self._array) != len(frame):
            raise StrategyError(
                f"precomputed signal array has {len(self._array)} entries for a "
                f"{len(frame)}-bar segment. Pass a pandas Series indexed by "
                f"timestamp if the run spans more than one contract segment.")
        return self._array


@dataclass(frozen=True)
class Costs:
    """Commission and slippage. Neither has a default -- that is R7.

    Build one by naming a profile from symbology.yaml:

        Costs.profile('NQ', 'costed')

    or by stating both numbers outright. There is no third way, and no way
    that involves leaving one of them out.
    """
    commission: float
    slippage: float

    @classmethod
    def profile(cls, instrument, name):
        table = _symbology(instrument).get('costs') or {}
        if name not in table:
            raise StrategyError(
                f"{instrument} has no cost profile {name!r} "
                f"(have: {sorted(table)}). R7: a run names its costs.")
        p = table[name]
        missing = [k for k in ('commission', 'slippage') if k not in p]
        if missing:
            raise StrategyError(
                f"cost profile {instrument}.{name} is missing {missing}. "
                f"R7: a profile that omits one of them is a default in "
                f"disguise.")
        return cls(commission=float(p['commission']), slippage=float(p['slippage']))

    def __str__(self):
        return f"commission ${self.commission:g}/rt, slippage {self.slippage:g} pts"


@dataclass(frozen=True)
class Strategy:
    """Everything a run needs, and nothing a run does not.

    `signals` is the plug-in contract, CONSTITUTION R12:
    `signals(bars) -> np.ndarray of -1/0/1`, one opinion per bar. It knows
    nothing about positions, brackets, fills or money.

    `costs` is either a profile name from symbology.yaml ('costed', 'zero') or
    an explicit `Costs(...)`. It has no default: see the module docstring.

    `overlay` is SPEC 12.5. SPEC 12 is REGISTERED, NOT IMPLEMENTED, so the only
    accepted value is None -- the around-the-clock default of SPEC 12.1. It is
    a required field rather than an optional one so that a strategy file states
    its window rather than inheriting one silently; when SPEC 12 is built, the
    field is already there and every existing strategy already declares it.
    """
    name: str
    signals: Callable
    stop_pts: float
    target_pts: float
    instrument: str
    costs: Union[str, Costs]
    overlay: Any

    # SPEC 13 stop management. All zero is the fixed stop the rig has always
    # had, so an existing Strategy behaves exactly as before. These have
    # defaults where costs deliberately do not (R7): a cost you did not name
    # silently changes what a result MEANS, whereas a stop that does not move
    # is the plain reading of "stop_pts", not a hidden assumption.
    be_trigger_pts: float = 0.0
    be_offset_pts: float = 0.0
    trail_pts: float = 0.0
    # Exit reason 4. The position closes on the next OPPOSITE signal, filled at
    # the following bar's open. With it, target_pts may be 0 -- meaning no
    # target at all, the opposite signal IS the profit exit and the stop is the
    # only bracket. Everywhere else a zero target would exit at the entry
    # price, so the engine treats 0 as "no target" only because this mode makes
    # that reachable.
    exit_on_opposite: bool = False
    # ATR stops. 0 = stop_pts/target_pts are POINTS, as they always were.
    # N > 0 = they are TENTHS of ATR(N) at the signal bar: sl 15 is 1.5 x ATR.
    # Breakeven and trail stay in points either way.
    atr_len: int = 0
    # SCALE-OUT (A18). > 0 adds a second contract per entry with this target,
    # same stop and stop management. 0 = one contract, as always.
    target2_pts: float = 0.0
    # STRUCTURAL TRAIL (A56). '' = off. 'fvg' or 'piv:K': the stop trails the
    # latest bullish/bearish gap edge, or the latest confirmed K-bar pivot.
    struct_trail: str = ''
    # LONG ONLY (A57). True = sell signals never open a short; with
    # exit_on_opposite they still close a long. False = both sides.
    long_only: bool = False
    # STEPPED TRAIL (A58). After step_trigger_pts of profit the trail distance
    # becomes step_trail_pts. 0/0 = off.
    step_trigger_pts: float = 0.0
    step_trail_pts: float = 0.0
    # LOCK LADDER (A59). ((trigger, lock), ...): at +trigger points of profit
    # the stop is at least entry + lock. () = off.
    lock_ladder: tuple = ()
    # CLOSE-BASED BREAKEVEN (A60). (bec_n, bec_off, bed_n): stop to entry after
    # bec_n consecutive closes beyond entry + bec_off, or after bed_n
    # consecutive candles closing in the trade's direction. (0, 0, 0) = off.
    close_be: tuple = (0, 0.0, 0)
    flat_at: int = 0          # A62: flatten at this ET HHMM each day; 0 = off
    # HA STOP (A61). > 0: the stop is the signal bar's Heikin Ashi low/high
    # and the first target is this many times that distance. stop_pts and
    # target_pts are then unused. 0 = off.
    ha_stop_rr: float = 0.0
    # RUNNER (A61). With a second contract: at TP1 the stop goes to entry and
    # only then does the structural trail move it.
    runner: bool = False
    # CANDLE STOP (A64). (cap, n): cap > 0 puts the stop one tick behind the
    # trigger candle (last n bars to the signal bar), at most cap points away.
    candle_stop: tuple = (0.0, 0)
    # RUNNER KEEP (A64). With runner: at TP1 the stop goes to entry minus this
    # fraction of the initial risk. 0 = entry (A61).
    runner_keep: float = 0.0
    # DAILY CAPS (A65). (max entries, max losing entries) per ET day; 0 = no cap.
    day_caps: tuple = (0, 0)
    # OR STOP (A67). (HHMM, minutes, RR): stop at the opposite edge of that ET opening range,
    # target RR x the actual stop. (0, 0, 0.0) = off.
    or_stop: tuple = (0, 0, 0.0)
    # TIME EXIT (A68). Market exit at the open N bars after entry; 0 = off.
    time_exit: int = 0
    # CONDITIONAL TIME EXIT (A83). (N bars, X): exit at the open N bars after entry if the prior close is
    # at or beyond -X x the initial risk. (0, 0.0) = off.
    ctime_exit: tuple = (0, 0.0)
    # FVG-LIQ (A84 / A85): (tf, k, mode, rr) levels, pivot target flag, limit-entry bars. Off by default.
    fvg_levels: tuple = (0, 0, 0, 0.0)
    pivot_target: int = 0
    limit_entry: int = 0
    pb1: tuple = (0, 0, 0, 0, 0)          # A87 / A88: PB1 levels (lookback, buffer ticks, ema, expiry, mode)
    pb1_half: float = 0.0                 # A89: half-risk body >= k x ATR
    imp: tuple = (0, 0.0)                  # A107: IMPULSE stop order (tf, rr); (0, 0.0) = off
    lsx: tuple = (0, 0.0, 0, 0.0, 0.0, 0)  # A99 / A106: LSFVG stop (tf, gap, age, buf ticks, rr, sl); (0, ...) = off
    nt8_stop: tuple = (0, 0.0, 0.0, 0.0)   # A86: NT8-style stop level from the signal bar; (0, ...) = off
    ber_k: float = 0.0        # A81: breakeven at ber_k x the trade's own initial stop distance; 0 = off
    trk_k: float = 0.0        # A90: structural trail only after +trk_k x initial risk; 0 = always on
    # STOP-ENTRY OCO (A77). (K bars, N bars live, RR); (0, 0, 0.0) = off.
    stop_entry: tuple = (0, 0, 0.0)

    def __post_init__(self):
        if not self.name or not str(self.name).strip():
            raise StrategyError("a strategy must be named; the name goes in the ledger")
        if not callable(self.signals):
            # A precomputed array is the other accepted form (Part B). It is
            # wrapped into a callable HERE, so everything downstream of this
            # line sees one shape and there is no second code path.
            arr = getattr(self.signals, 'values', self.signals)
            if isinstance(arr, np.ndarray) or isinstance(self.signals, pd.Series):
                object.__setattr__(self, 'signals',
                                   PrecomputedSignals(self.signals))
            else:
                raise StrategyError(
                    f"signals must be a callable or a precomputed -1/0/1 array "
                    f"(numpy array or pandas Series indexed by bar timestamp), "
                    f"got {type(self.signals).__name__}")
        # The stop is ALWAYS required. A zero target is legal only with
        # exit_on_opposite, where the opposite signal is the profit exit --
        # everywhere else a zero target means "exit at the entry price", which
        # is a bug wearing a parameter's clothes.
        v = self.stop_pts
        if not isinstance(v, (int, float)) or v <= 0:
            raise StrategyError(f"stop_pts must be a positive number, got {v!r}")
        v = self.target_pts
        if not isinstance(v, (int, float)) or v < 0:
            raise StrategyError(f"target_pts must be a non-negative number, got {v!r}")
        if v == 0 and not self.exit_on_opposite:
            raise StrategyError(
                "target_pts is 0 and exit_on_opposite is not set, so this "
                "strategy would exit at its own entry price on the entry bar. "
                "Set a target, or set exit_on_opposite so the next opposite "
                "signal is the exit.")
        for f in ('be_trigger_pts', 'be_offset_pts', 'trail_pts'):
            v = getattr(self, f)
            if not isinstance(v, (int, float)) or v < 0:
                raise StrategyError(f"{f} must be a non-negative number, got {v!r}")
        if not isinstance(self.target2_pts, (int, float)) or self.target2_pts < 0:
            raise StrategyError(f"target2_pts must be a non-negative number, got {self.target2_pts!r}")
        if not isinstance(self.atr_len, int) or self.atr_len < 0:
            raise StrategyError(f"atr_len must be a non-negative int, got {self.atr_len!r}")
        if self.be_offset_pts and not self.be_trigger_pts:
            raise StrategyError(
                "be_offset_pts is set but be_trigger_pts is 0, so the breakeven "
                "never fires and the offset does nothing. State the trigger.")
        if self.overlay is not None:
            raise StrategyError(
                f"overlay={self.overlay!r} is not runnable. SPEC 12 (the session "
                f"model) is REGISTERED, NOT IMPLEMENTED -- see SPEC.md item 12. "
                f"The only accepted value is None, which is SPEC 12.1's "
                f"around-the-clock default. Accepting an overlay string here "
                f"would silently produce an unfiltered run under a filtered "
                f"name.")
        # Resolve now, not at run time: a strategy that names a cost profile
        # that does not exist should fail where it is written.
        object.__setattr__(self, 'costs', self.resolved_costs)

    @property
    def resolved_costs(self):
        if isinstance(self.costs, Costs):
            return self.costs
        if isinstance(self.costs, str):
            return Costs.profile(self.instrument, self.costs)
        raise StrategyError(
            f"costs must be a profile name from symbology.yaml or a Costs(...), "
            f"got {self.costs!r}. R7: there is no default.")

    @property
    def tick_size(self):
        return float(_symbology(self.instrument)['tick'])

    @property
    def point_value(self):
        return float(_symbology(self.instrument)['point_value'])

    def describe(self):
        c = self.resolved_costs
        sm = self.stop_management or 'fixed stop'
        return (f"{self.name}  [{self.instrument}]  "
                f"SL {self.stop_pts:g} / TP {self.target_pts:g} pts  |  {c}  |  "
                f"{sm}  |  overlay: none (SPEC 12.1, 23h)")

    @property
    def stop_management(self):
        """A short description of SPEC 13 settings, or '' when the stop is fixed."""
        bits = []
        if self.be_trigger_pts:
            bits.append(f"BE at +{self.be_trigger_pts:g}"
                        + (f" offset {self.be_offset_pts:g}" if self.be_offset_pts else ""))
        if self.trail_pts:
            bits.append(f"trail {self.trail_pts:g}")
        if self.exit_on_opposite:
            bits.append("exit-on-signal")
        if self.target2_pts:
            bits.append(f"2nd contract TP {self.target2_pts:g}")
        if self.atr_len:
            bits.append(f"SL/TP in 0.1 x ATR({self.atr_len})")
        if self.struct_trail:
            bits.append(f"trail behind {self.struct_trail}")
        if self.long_only:
            bits.append("long only")
        if self.lock_ladder:
            bits.append("lock " + ", ".join(f"+{t:g}->{l:g}" for t, l in self.lock_ladder))
        if self.step_trail_pts:
            bits.append(f"trail {self.step_trail_pts:g} after +{self.step_trigger_pts:g}")
        return ', '.join(bits)
