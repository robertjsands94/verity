# CONSTITUTION.md — non-negotiable. Violating any rule = the build fails.

> **Read [CLAUDE.md](CLAUDE.md) first** — how to change this repo, and the rules that must not be weakened.

## R1. ONE OF EACH
- Exactly one runner: `grid_sweep.py` (A26). No file may be named
  *_harness.py, *_runner.py, run_*.py, *_debug*.py, *_opt*.py, or *2.py.
- Every strategy class is defined in `strategies/` exactly once. A class name
  defined in two files is a build failure.
- Every instrument spec (tick size, multiplier, margin, commission) lives in
  `symbology.yaml`. A numeric literal for margin, multiplier, or tick size
  anywhere else is a build failure.

## R2. NO DEAD CODE
- Every .py file must be imported by something reachable from grid_sweep.py,
  or be a test. Unreachable modules are deleted, not kept "for reference".
- Named exception: `web/` is a presentation layer, excluded from R2
  reachability, and may not be imported by `engine/` or `oracle/`.
  The exclusion buys nothing in the other direction: the non-import rule is
  enforced by guard.py R10, so presentation code can never reach the engine.

## R3. NO FUTURE DATA
- `.bfill()`, `.backfill()`, `.interpolate()`, and negative `.shift()` are banned
  in every file. Warm-up NaNs are dropped, never filled.
- A signal computed from bar i's CLOSE may only produce an entry at bar i+1's
  OPEN or later. Indicators are computed on closed bars and are causally safe as
  written; do NOT add a defensive .shift(1) on top of them.
- The enforcement point is the engine, not the indicator: the simulator must
  assert entry_idx == signal_idx + 1 for every trade. That single assertion is
  what proves no lookahead.

## R4. FILLS ARE PRICED OFF FILLS
- Entry executes at the open of the bar AFTER the signal bar.
- Stop and target are priced off the actual entry fill price, never a bar close.
- If stop and target are both touched inside one bar, the STOP is taken.
- Stop management (breakeven, trailing) and a scale-out second contract exist
  only as SPEC 13 and AMENDMENTS A18 define them: a stop moves only from bars
  strictly before the one it is tested on, and never against the position.

## R5. IS IS NOT A RESULT; HOLDOUTS ARE SPENT ONCE
- The split is SPEC 11: IS, OOS1, OOS2, fixed in `rig/periods.py`. Walk-forward
  is retired (A26). In-sample metrics may be shown but are labelled
  "NOT A RESULT".
- OOS1 and OOS2 open only through `run(s, open_holdout=..., hypothesis=...)`,
  which writes a ledger entry first; a second opening for the same pair is an
  error. The hypothesis is written in `HYPOTHESES.md` before it is opened.
- The FINAL holdout (SPEC 11.6) is every bar at or after `FINAL_START`.
  Discovery cannot load it; only `rig.final.evaluate_final` reads it, for one
  frozen strategy, once, ledgered in `ledgers/final_holdout.json` first.

## R6. CONFIG BUDGET
- Maximum 50 parameter combinations per hypothesis. Hard-coded cap in the sweep
  runner. Exceeding it raises, it does not warn.
- Dated exceptions (bounded to one hypothesis; the default cap is unchanged):
  - 2026-09-05 — hypothesis 001 (its prereg file is retired): cap raised to 252
    for that hypothesis only, to make the pre-registered neighbour test
    possible. Does not carry to any later sweep.
  - 2026-09-05 — hypothesis 004 (walk-forward, retired by A26): cap raised to 252
    for that hypothesis only, so the walk-forward IS sweep reuses the 001 grid
    unchanged rather than re-specifying selection between studies. Does not
    carry to any later sweep.
- Every sweep result table must include a matched control (same trade count,
  same session distribution, randomized entries) in an adjacent column.

## R7. COSTS ARE MANDATORY
- Commission and slippage are required arguments with no defaults. A run with
  zero costs must print "ZERO-COST RUN — NOT TRADEABLE" on every output page.

## R8. VISUAL PROOF — RETIRED (A26)
- `report.pdf` was produced by `rig/report.py` for the walk-forward pipeline,
  which is deleted. Visual inspection is now the dashboard, whose every number
  traces to a parquet cell (`tests/test_dashboard_parity.py`).

## R9. STRICT ORACLE ISOLATION
- oracle/spec_oracle.py may not import from engine/, and engine/ may not import from oracle/. test_parity.py must pass before any result is reported.

## R10. PRESENTATION LAYER IS ONE-DIRECTIONAL
- `web/` is excluded from R2 reachability and may not be imported by `engine/`
  or `oracle/`.

## R11. THE DASHBOARD READS, IT DOES NOT COMPUTE
- `web/build_dashboard.py` may READ `results/` but may not import from `engine/`
  or `oracle/`. Every number it displays must trace to a column in a results
  parquet. A metric absent from the parquet is omitted, never invented.

## R12. A STRATEGY EMITS DIRECTION, NOTHING ELSE
- Every strategy is a module in `strategies/` exposing exactly
  `signals(bars: pd.DataFrame, **params) -> np.ndarray` of -1/0/1, one per bar.
- No position awareness, no exits, no orders. A file in `strategies/` that
  references position, entry, exit, stop, target, order or pnl is a build
  failure. Those concepts belong to `engine/`.

## R13. THE SPLIT IS THE ONLY CODE PATH
Every result is produced over the three periods declared in SPEC 11 — IS, OOS1, OOS2 — and never over a single undivided series.

**R13a.** The raw simulator may be called only from `engine/backtest.py`. Every other call site goes through `run_backtest`, which returns all three periods or raises. There is no period argument, no flag and no quick mode. A code path that can produce a single-period result is deleted, not deprecated — including test helpers. A test that needs one period declares a fixture spanning all three, with two of them trivially short.

**R13b.** A literal date may appear only in `periods.py`. A second copy of a boundary is how two runs end up reporting the same period name over different bars. Docstrings are exempt; string literals in code are not.

Enforced by `guard.py` check R13, both halves, on every commit.

## R14. ONE ARTEFACT WRITER
- Only `rig/sweep.py` writes sweep artefacts: `results/spec11_grid*` and the
  dashboard's `_curve_times.json`, `_panels.json` and `_hours.json`. Two sweep
  runners once diverged silently; a second writer is how that happens again.
  Tests are exempt. Enforced by `guard.py` R14.

## R15. THE PLAN IS FINGERPRINTED
- The sweep's parameters live in `grid_sweep.py`, and `grid_sweep.py` must be
  listed in `rig/archive.py`'s `FINGERPRINTED`, so every run records the exact
  plan it ran (git commit + content hash). Enforced by `guard.py` R15.
