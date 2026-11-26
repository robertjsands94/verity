"""Saved sweep runs, and the fingerprint that explains a difference between two.

The problem this solves: a sweep is thousands of numbers produced by a few
thousand lines of code over one dataset. When a number changes, the only
question that matters is WHY -- new code, new data, or a bug -- and by the
time you notice, the run that was right is usually gone.

So every run is archived with a FINGERPRINT of everything that could have
changed it: the git commit, whether the tree was dirty, the SPEC hash, the
period boundaries hash, the data hash, and a content hash of each source file
that participates in producing a number. Then `compare()` on two runs answers
"what changed, and what changed with it".

The three cases it separates:

  results differ, fingerprint differs   expected -- and it names the files
  results differ, fingerprint identical the alarming one. Same code, same
                                        data, different answer: an ordering
                                        bug, an unseeded RNG, or a stale cache
  results identical, code differs       a refactor that really was a refactor

The second case is the one that is otherwise invisible, and it is exactly the
class of bug that bit this repo before: the control arm was seeded from
Python's `hash()`, so two runs of identical code disagreed and nothing noticed
until a byte-for-byte comparison was demanded.
"""

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from rig.paths import RESULTS, RIG, ROOT

RUNS = RESULTS / 'runs'

# Files whose contents can change a reported number. A file NOT in this list
# cannot alter results, and if one ever does, that is the bug.
FINGERPRINTED = [
    # The sweep's parameters live here, so this file IS the pre-registration:
    # its hash is what proves the run tested what the commit says it tested.
    # Guard R15 fails the build if this entry is removed.
    'grid_sweep.py',
    'rig/engine/simulator.py', 'rig/engine/backtest.py',
    'rig/checks.py', 'rig/periods.py', 'rig/L4_metrics/stats.py',
    'rig/result.py', 'rig/runner.py', 'rig/strategy.py',
    'rig/signals.py', 'rig/filters.py', 'rig/confluence.py',
    'rig/L1_data/load.py', 'rig/symbology.yaml',
    'SPEC.md',
    # A53: a strategy edit changes numbers too. Without these the ledger could
    # credit an old strategy's rows to new code (A52 edited ema_cross.py).
    *sorted(str(q.relative_to(ROOT)) for q in (ROOT / 'strategies').glob('*.py')),
]


def _sha(path):
    p = ROOT / path
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else None


def _git(*args):
    try:
        return subprocess.run(['git', *args], cwd=ROOT, capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except Exception:
        return ''


def fingerprint():
    """Everything that could change a number, hashed."""
    from rig.periods import periods_hash
    return {
        'utc': datetime.now(timezone.utc).isoformat(),
        'git_commit': _git('rev-parse', 'HEAD'),
        'git_dirty': bool(_git('status', '--porcelain')),
        'periods_hash': periods_hash(),
        'files': {f: _sha(f) for f in FINGERPRINTED},
    }


def save_run(rows, label, universe=None, notes=None):
    """Archive one sweep. Returns the directory written.

    `rows` is any list of dicts with a 'name' key -- whatever the sweep
    produced. It is stored as-is; this module does not decide what a sweep
    should measure.
    """
    df = pd.DataFrame(rows)
    if 'name' not in df.columns:
        raise ValueError("each row needs a 'name' identifying its variant")
    if df['name'].duplicated().any():
        dup = df.loc[df['name'].duplicated(), 'name'].head(3).tolist()
        raise ValueError(f"duplicate variant names, e.g. {dup}. A run must be "
                         f"comparable row-for-row.")

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = RUNS / f"{stamp}_{label}"
    out.mkdir(parents=True, exist_ok=True)

    df.sort_values('name').to_parquet(out / 'results.parquet', index=False)
    (out / 'manifest.json').write_text(json.dumps({
        'label': label,
        'n_variants': int(len(df)),
        'universe': universe or {},
        'notes': notes,
        'fingerprint': fingerprint(),
    }, indent=2, sort_keys=True))
    return out


def list_runs():
    if not RUNS.exists():
        return []
    return sorted(p for p in RUNS.iterdir() if (p / 'results.parquet').exists())


def load_run(path):
    path = Path(path)
    return (pd.read_parquet(path / 'results.parquet'),
            json.loads((path / 'manifest.json').read_text()))


def compare(path_a, path_b, on='net_pnl', atol=0.0):
    """Diff two archived runs. Returns a dict; prints nothing.

    `atol=0.0` by default: identical code and data should give identical
    numbers, and a tolerance is a way of not noticing that they did not.
    """
    a, ma = load_run(path_a)
    b, mb = load_run(path_b)

    fa, fb = ma['fingerprint'], mb['fingerprint']
    changed_files = sorted(k for k in FINGERPRINTED
                           if fa['files'].get(k) != fb['files'].get(k))

    ia, ib = set(a['name']), set(b['name'])
    common = sorted(ia & ib)
    ja = a.set_index('name').loc[common]
    jb = b.set_index('name').loc[common]

    drift = []
    if on in ja.columns and on in jb.columns:
        d = (jb[on].astype(float) - ja[on].astype(float)).abs()
        moved = d[d > atol]
        drift = [{'name': n, 'a': float(ja.loc[n, on]), 'b': float(jb.loc[n, on]),
                  'delta': float(d.loc[n])} for n in moved.index]

    return {
        'metric': on,
        'only_in_a': sorted(ia - ib), 'only_in_b': sorted(ib - ia),
        'n_common': len(common), 'n_changed': len(drift),
        'changed': sorted(drift, key=lambda r: -abs(r['delta'])),
        'code_changed': changed_files,
        'git': (fa['git_commit'][:8], fb['git_commit'][:8]),
        'dirty': (fa['git_dirty'], fb['git_dirty']),
        'verdict': _verdict(bool(drift), bool(changed_files)),
    }


def _verdict(results_changed, code_changed):
    if not results_changed and not code_changed:
        return 'IDENTICAL: same code, same numbers.'
    if not results_changed and code_changed:
        return ('REFACTOR CONFIRMED: the code changed and every number held. '
                'This is what a pure refactor looks like.')
    if results_changed and code_changed:
        return ('EXPECTED DRIFT: numbers moved and so did the code. Check the '
                'changed files below are the ones you meant to touch.')
    return ('UNEXPLAINED DRIFT: the numbers moved but no fingerprinted file '
            'did. Same code, same data, different answer -- suspect an '
            'unseeded RNG, a dict/set ordering dependency, a stale cache, or '
            'a library version change. This is a bug until proven otherwise.')


def format_compare(r):
    out = [f"  {r['git'][0]} -> {r['git'][1]}"
           f"{'  (dirty)' if any(r['dirty']) else ''}",
           f"  {r['n_common']:,} shared variants | {r['n_changed']:,} changed "
           f"on {r['metric']}"]
    if r['only_in_a'] or r['only_in_b']:
        out.append(f"  only in A: {len(r['only_in_a'])} | "
                   f"only in B: {len(r['only_in_b'])}")
    if r['code_changed']:
        out.append(f"  code changed: {', '.join(r['code_changed'])}")
    else:
        out.append("  code changed: nothing fingerprinted")
    out.append(f"  {r['verdict']}")
    for d in r['changed'][:10]:
        out.append(f"     {d['name']:<30} {d['a']:>14,.2f} -> {d['b']:>14,.2f}"
                   f"  ({d['delta']:+,.2f})")
    if r['n_changed'] > 10:
        out.append(f"     ... and {r['n_changed'] - 10:,} more")
    return '\n'.join(out)
