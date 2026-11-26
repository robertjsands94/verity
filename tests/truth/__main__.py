"""python3 -m tests.truth -- run the Truth Suite and print a verdict.

Exit code 0 only if every case passes. Reads nothing from results/, writes
nothing anywhere, never touches the final holdout (all bars are synthetic and
sit inside OOS1).
"""
import sys
import traceback

from tests.truth.cases import CASES, TruthFailure


def main():
    print("BACKTEST ENGINE TRUTH SUITE\n")
    failed = []
    for case in CASES:
        try:
            case()
            print(f"[PASS] {case.__name__}")
        except TruthFailure as f:
            print(f"[FAIL] {case.__name__}")
            failed.append((case.__name__, f))
        except Exception as e:                      # a crash is a failure too
            print(f"[FAIL] {case.__name__}")
            failed.append((case.__name__, TruthFailure(
                'no exception', repr(e), reason=traceback.format_exc(limit=3))))
    for name, f in failed:
        print(f"\nTEST: {name}\nEXPECTED: {f.expected!r}\nACTUAL: {f.actual!r}\n"
              f"RELEVANT BAR: {f.bar}\nRELEVANT TRADE: {f.trade}\n"
              f"FAILURE REASON: {f.reason}")
    print(f"\n{len(CASES) - len(failed)} passed\n{len(failed)} failed\n")
    print(f"ENGINE TRUTH STATUS: {'PASS' if not failed else 'FAIL'}")
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
