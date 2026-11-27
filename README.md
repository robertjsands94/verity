# Verity: a futures backtesting engine whose numbers can be believed

Most retail backtests lie, and almost always in the trader's favour. They use future data without noticing, reuse the holdout until it stops being one, assume zero costs, and resolve a bar that hits both the stop and the target as a win.

**Verity** is the core of a private research system for 1-minute NQ (Nasdaq-100 E-mini) futures. It is built so that each of those mistakes is **impossible or loud**.

**Stack:** Python · NumPy · pandas · Numba (JIT simulation kernel) · PyArrow · pytest

---

## Guarantees

| Guarantee | Enforced by |
|---|---|
| **No lookahead.** A signal on bar *i* fills at the open of bar *i+1* | Kernel assert, Truth Suite `no_lookahead` |
| **One code path.** Every trade comes from `simulate()` + `assemble()`, and only `rig/engine/backtest.py` calls the kernel | `rig/guard.py` (R13a) |
| **Three periods, always** (in-sample, OOS1, OOS2), with dates defined in one file | `rig/periods.py`, `test_period_integrity.py` |
| **Holdouts are single-use.** Opening one needs a written hypothesis and writes a ledger entry first | `rig/runner.py`, `test_front_door.py` |
| **Same-bar ties follow NinjaTrader 8.** When the stop and the target are both hit on one bar, the bar is walked open → nearer extreme → farther extreme, and the side reached first fills (SPEC 5, A55). One fixed rule, not a parameter | `test_tie_nt8.py`, `test_tie_policy.py`, `test_tie_fixture.py` |
| **Costs are never defaulted.** Commission and slippage must be declared | `rig/strategy.py`, guard R7 |
| **DST-correct sessions** that end before the 17:00 ET halt | `test_session_model.py` |
| **9 trade-level checks** on every period of every run | `rig/checks.py` |
| **Reproducibility.** Every run records its git commit and a content hash of the code | `rig/archive.py` |

## Pipeline

```
1-min bars
  -> load (final holdout dropped at the door)   rig/L1_data/load.py
  -> split IS | OOS1 | OOS2                     rig/periods.py
  -> signals(bars) -> -1 / 0 / 1                strategies/*.py  (pure functions, no money)
  -> simulate()                                 rig/engine/  (Numba kernel)
  -> assemble(): 9 checks + metrics             rig/checks.py, rig/result.py, rig/L4_metrics/
```

## Run it

```bash
pip install -r requirements.txt
python3 -m tests.truth     # 14 hand-checkable cases: gaps through stops, same-bar ties,
                           # long and short P&L, no lookahead, determinism, invariants
python3 -m pytest tests    # 71 tests
```

Both run on synthetic bars, so no market data is needed:

```
14 passed
0 failed
ENGINE TRUTH STATUS: PASS
```

## A strategy is a pure function

```python
# strategies/ema_cross.py -- signals only. No positions, no money (rule R12).
def signals(bars, fast_span=9, slow_span=21):
    ...
    return sig   # -1 short, 0 flat, 1 long, one value per bar
```

Three example strategies are included (EMA cross, Donchian breakout, RSI cross). They are textbook rules, shown as **examples, not edges**.

## What's public and what isn't

This repository is the **engine and its integrity layer**. The private system it comes from adds a 360k-configuration sweep funnel, prop-firm rule modelling (trailing drawdown, daily loss limits), a results dashboard, an equities port with RVOL stock selection, and a Renko research engine with tick-exact NinjaTrader 8 parity. I'm happy to walk through those in an interview.

## Read more

- [SPEC.md](SPEC.md): exact behaviour (fills, ties, sessions, costs, metric definitions)
- [CONSTITUTION.md](CONSTITUTION.md): the research rules the engine enforces

---

Built by **Robert Sands**, a systematic futures trader (NQ/MNQ, GC/MGC) who builds research tooling in Python, NinjaScript (C#) and Pine Script.
