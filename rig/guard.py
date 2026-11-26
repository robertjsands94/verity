import ast
import os
import sys
import re
from pathlib import Path

def get_all_py_files(root_dir):
    py_files = []
    for root, dirs, files in os.walk(root_dir):
        if '.git' in root or 'venv' in root or '__pycache__' in root or 'fixture' in root:
            continue
        for file in files:
            if file.endswith('.py'):
                py_files.append(Path(root) / file)
    return py_files

def parse_ast(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return ast.parse(f.read(), filename=str(filepath))
    except Exception as e:
        return None

def check_r1a_filenames(py_files):
    # *_harness.py, *_runner.py, run_*.py, *_debug*.py, *_opt*.py, *2.py
    patterns = [
        re.compile(r'.*_harness\.py$'),
        re.compile(r'.*_runner\.py$'),
        re.compile(r'^run_.*\.py$'),
        re.compile(r'.*_debug.*\.py$'),
        re.compile(r'.*_opt.*\.py$'),
        re.compile(r'.*2\.py$')
    ]
    failures = []
    for fp in py_files:
        name = fp.name
        for p in patterns:
            if p.match(name):
                failures.append(f"{fp}:0 - Banned filename pattern")
    return failures

def check_r1b_duplicate_classes(py_files):
    class_map = {}
    failures = []
    for fp in py_files:
        tree = parse_ast(fp)
        if not tree: continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                if node.name in class_map:
                    failures.append(f"{fp}:{node.lineno} - Duplicate class '{node.name}' (first defined in {class_map[node.name]})")
                else:
                    class_map[node.name] = f"{fp}:{node.lineno}"
    return failures

def is_numeric_constant(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)) and isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)):
        return True
    return False

def contains_symbology_word(name):
    if not isinstance(name, str): return False
    name = name.lower()
    return any(w in name for w in ['margin', 'multiplier', 'tick', 'point_value'])

def check_r1c_symbology(py_files):
    failures = []
    for fp in py_files:
        tree = parse_ast(fp)
        if not tree: continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and contains_symbology_word(target.id):
                        if is_numeric_constant(node.value):
                            failures.append(f"{fp}:{node.lineno} - Numeric literal assigned to '{target.id}'")
            elif isinstance(node, ast.AnnAssign):
                if isinstance(node.target, ast.Name) and contains_symbology_word(node.target.id):
                    if node.value and is_numeric_constant(node.value):
                        failures.append(f"{fp}:{node.lineno} - Numeric literal assigned to '{node.target.id}'")
            elif isinstance(node, ast.Compare):
                # Check left and comparators
                names = []
                if isinstance(node.left, ast.Name): names.append(node.left.id)
                for comp in node.comparators:
                    if isinstance(comp, ast.Name): names.append(comp.id)
                
                has_symbology = any(contains_symbology_word(n) for n in names)
                has_numeric = is_numeric_constant(node.left) or any(is_numeric_constant(c) for c in node.comparators)
                
                if has_symbology and has_numeric:
                    failures.append(f"{fp}:{node.lineno} - Numeric literal compared against symbology term")
    return failures

def resolve_import(root_dir, module_name):
    parts = module_name.split('.')
    path = root_dir.joinpath(*parts).with_suffix('.py')
    if path.exists(): return path
    path = root_dir.joinpath(*parts, '__init__.py')
    if path.exists(): return path
    return None

def _is_test_entry(fp):
    """Files pytest loads without anything importing them.

    'tests' is checked as well as 'test': the directory in this repo is
    tests/, so the original check never matched it and only caught files
    named test_*.py. A support module beside them -- a fixture builder, a
    baseline generator -- was therefore reported as dead code despite being
    reachable from the suite. Matching the directory is what the rule always
    meant; it is not a new exemption.
    """
    return ('test' in fp.parts or 'tests' in fp.parts
            or fp.name.startswith('test_') or fp.name == 'conftest.py')


# The declared entry points of the repo. Reachability is measured from these.
#
# grid_sweep.py is the front door -- the one file a user edits -- and it
# reaches rig/, which reaches the engine. It is listed EXPLICITLY rather than
# inferred from `if __name__ == '__main__'`, because inferring it would let any
# file exempt itself from R2 by growing a main block.
# rig/main.py was the second door (the prereg-001/002 walk-forward pipeline)
# until A26 retired it; grid_sweep.py is now the only one.
R2_ENTRY_POINTS = ('grid_sweep.py',)


def check_r2_dead_code(py_files, root_dir):
    entries = [root_dir / name for name in R2_ENTRY_POINTS]
    missing = [str(e) for e in entries if not e.exists()]
    if missing:
        return [f"{m}:0 - declared R2 entry point not found" for m in missing]

    visited = set()
    queue = list(entries)
    
    # Also seed test files as entry points since they can legitimately import
    # helpers (like oracle/). conftest.py is an entry point too: pytest loads it
    # without anything importing it, so reachability cannot see it.
    for fp in py_files:
        if _is_test_entry(fp):
            queue.append(fp)
            
    while queue:
        current = queue.pop(0)
        if current in visited: continue
        visited.add(current)
        
        tree = parse_ast(current)
        if not tree: continue
        
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    resolved = resolve_import(root_dir, alias.name)
                    if resolved and resolved not in visited:
                        queue.append(resolved)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    resolved = resolve_import(root_dir, node.module)
                    if resolved and resolved not in visited:
                        queue.append(resolved)
                    # `from rig import sweep` imports a MODULE, not a name, and
                    # resolving only `rig` stops at rig/__init__.py -- which
                    # would mark every such module unreachable. Each imported
                    # name is therefore also tried as a submodule. A name that
                    # is an ordinary object simply does not resolve to a file.
                    for alias in node.names:
                        sub = resolve_import(root_dir,
                                             f"{node.module}.{alias.name}")
                        if sub and sub not in visited:
                            queue.append(sub)
                        
    failures = []
    for fp in py_files:
        if fp not in visited:
            if not _is_test_entry(fp):
                if fp.name != 'guard.py': # guard.py is our script
                    if 'web' in fp.parts:   # R2 named exception: presentation layer
                        continue
                    failures.append(f"{fp}:0 - Unreachable dead code "
                                    f"(not imported from {' or '.join(R2_ENTRY_POINTS)})")
    return failures

def check_r3_future_data(py_files):
    failures = []
    for fp in py_files:
        tree = parse_ast(fp)
        if not tree: continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute):
                    attr = node.func.attr
                    if attr in ['bfill', 'backfill', 'interpolate']:
                        failures.append(f"{fp}:{node.lineno} - Banned method '.{attr}()' used")
                    elif attr == 'shift':
                        # Check for negative constant
                        for arg in node.args:
                            if isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.USub) and isinstance(arg.operand, ast.Constant):
                                failures.append(f"{fp}:{node.lineno} - '.shift()' called with negative constant")
                            elif isinstance(arg, ast.Constant) and isinstance(arg.value, (int, float)) and arg.value < 0:
                                failures.append(f"{fp}:{node.lineno} - '.shift()' called with negative constant")
                        for kw in node.keywords:
                            if kw.arg == 'periods':
                                arg = kw.value
                                if isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.USub) and isinstance(arg.operand, ast.Constant):
                                    failures.append(f"{fp}:{node.lineno} - '.shift()' called with negative constant")
                                elif isinstance(arg, ast.Constant) and isinstance(arg.value, (int, float)) and arg.value < 0:
                                    failures.append(f"{fp}:{node.lineno} - '.shift()' called with negative constant")
    return failures

R7_COST_NAMES = ('commission', 'slippage')


def check_r7_costs(py_files):
    failures = []
    for fp in py_files:
        tree = parse_ast(fp)
        if not tree: continue
        for node in ast.walk(tree):
            # A dataclass field is an annotated assignment at class scope, not
            # a function argument, but it generates an __init__ default just
            # the same. Without this clause `commission: float = 0.0` on a
            # Costs dataclass would be an R7 hole the function check cannot see.
            if isinstance(node, ast.ClassDef):
                for stmt in node.body:
                    if (isinstance(stmt, ast.AnnAssign)
                            and isinstance(stmt.target, ast.Name)
                            and stmt.target.id in R7_COST_NAMES
                            and stmt.value is not None):
                        failures.append(
                            f"{fp}:{stmt.lineno} - Default value provided for "
                            f"'{stmt.target.id}' (field of class {node.name})")
            if isinstance(node, ast.FunctionDef):
                # Check args and defaults
                num_defaults = len(node.args.defaults)
                num_args = len(node.args.args)
                for i, arg in enumerate(node.args.args):
                    if arg.arg in R7_COST_NAMES:
                        # Calculate if this arg has a default
                        if i >= num_args - num_defaults:
                            failures.append(f"{fp}:{node.lineno} - Default value provided for '{arg.arg}'")
                
                # Check kwonlyargs and kw_defaults
                for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
                    if arg.arg in R7_COST_NAMES and default is not None:
                        failures.append(f"{fp}:{node.lineno} - Default value provided for '{arg.arg}'")
    return failures

def _pkg(module_name):
    """The layer a dotted module name belongs to, ignoring the `rig.` prefix.

    Part A moved engine/, oracle/ and web/ inside rig/, so every import of them
    is now `rig.engine.…` rather than `engine.…`. The isolation rules match on
    the LAYER, so they strip the package prefix rather than being rewritten to
    look for `rig.engine` -- which would have quietly stopped matching anything
    the day the packages moved, leaving R9/R10/R11 passing vacuously.
    """
    parts = module_name.split('.')
    if parts and parts[0] == 'rig':
        parts = parts[1:]
    return parts[0] if parts else ''


def check_r9_oracle_isolation(py_files, root_dir):
    failures = []
    for fp in py_files:
        is_spec_oracle = len(fp.parts) >= 2 and fp.parts[-2:] == ('oracle', 'spec_oracle.py')
        is_engine = 'engine' in fp.parts
        
        if not is_spec_oracle and not is_engine:
            continue
            
        tree = parse_ast(fp)
        if not tree: continue
        
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    module_name = alias.name
                    if is_spec_oracle and _pkg(module_name) == 'engine':
                        failures.append(f"{fp}:{node.lineno} - oracle/spec_oracle.py imports from engine/")
                    if is_engine and _pkg(module_name) == 'oracle':
                        failures.append(f"{fp}:{node.lineno} - engine/ imports from oracle/")
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    module_name = node.module
                    if is_spec_oracle and _pkg(module_name) == 'engine':
                        failures.append(f"{fp}:{node.lineno} - oracle/spec_oracle.py imports from engine/")
                    if is_engine and _pkg(module_name) == 'oracle':
                        failures.append(f"{fp}:{node.lineno} - engine/ imports from oracle/")
    return failures

def check_r10_web_isolation(py_files, root_dir):
    """web/ is presentation only. Engine-side code may never import it."""
    failures = []
    for fp in py_files:
        if 'web' in fp.parts:
            continue
        is_engine_side = 'engine' in fp.parts or 'oracle' in fp.parts
        if not is_engine_side:
            continue

        tree = parse_ast(fp)
        if not tree: continue

        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for module_name in names:
                if _pkg(module_name) == 'web':
                    failures.append(f"{fp}:{node.lineno} - {fp.name} imports from web/ (presentation layer)")
    return failures

def check_r11_dashboard_isolation(py_files, root_dir):
    """web/build_dashboard.py may READ results/ but may not import engine/ or oracle/."""
    failures = []
    for fp in py_files:
        if fp.name != 'build_dashboard.py' or 'web' not in fp.parts:
            continue
        tree = parse_ast(fp)
        if not tree: continue
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for m in names:
                root = _pkg(m)
                if root in ('engine', 'oracle'):
                    failures.append(f"{fp}:{node.lineno} - build_dashboard.py imports from {root}/ "
                                    f"(may read results/ only)")
    return failures

FORBIDDEN_STRATEGY_WORDS = ('position', 'entry', 'exit', 'stop', 'target', 'order', 'pnl')

def check_r12_strategy_purity(py_files, root_dir):
    """A strategy states an opinion about direction. It does not trade.

    Files in strategies/ may not name the trading concepts that belong to
    engine/. Identifiers, attributes, arguments and string literals are all
    scanned; matching is substring and case-insensitive (deliberately strict, so
    stop_price and entryPrice are both caught). Docstrings are exempt, since a
    strategy is allowed to say in prose what it does not do.
    """
    failures = []
    for fp in py_files:
        if 'strategies' not in fp.parts:
            continue
        tree = parse_ast(fp)
        if not tree: continue

        docstrings = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                body = getattr(node, 'body', None)
                if body and isinstance(body[0], ast.Expr) and \
                   isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                    docstrings.add(id(body[0].value))

        for node in ast.walk(tree):
            tokens = []
            if isinstance(node, ast.Name): tokens = [node.id]
            elif isinstance(node, ast.Attribute): tokens = [node.attr]
            elif isinstance(node, ast.arg): tokens = [node.arg]
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                tokens = [node.name]
            elif isinstance(node, ast.keyword) and node.arg: tokens = [node.arg]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if id(node) in docstrings: continue
                tokens = [node.value]
            for tok in tokens:
                low = str(tok).lower()
                for word in FORBIDDEN_STRATEGY_WORDS:
                    if word in low:
                        failures.append(f"{fp}:{getattr(node, 'lineno', 0)} - strategy references "
                                        f"'{word}' in {tok!r} (strategies emit -1/0/1 only)")
                        break
    return failures

# --- R13: THE SPLIT IS THE ONLY CODE PATH ---------------------------------
# Two mechanical halves, both of which have to hold or a single-period result
# becomes expressible again:
#
#   R13a  the raw kernel `run_simulation` may be called ONLY from
#         engine/backtest.py. Anywhere else, it turns an undivided array into
#         trades, and trades into metrics, with nothing forcing three periods.
#         The fence is on the CALL, not the import, because an import that is
#         never called is harmless and an aliased call is not.
#
#   R13b  a literal date may appear ONLY in periods.py. A second copy of a
#         boundary is how two runs end up reporting the same period name over
#         different bars. Everything else derives its dates from that module.
#
# Docstrings are exempt from R13b: prose describing the split is not a second
# source of truth. String literals in code are not exempt.

R13_KERNEL = 'run_simulation'
R13_KERNEL_CALLERS = {os.path.join('rig', 'engine', 'backtest.py')}
R13_DATE_HOME = os.path.join('rig', 'periods.py')
R13_DATE_RE = re.compile(r'\b\d{4}-\d{2}-\d{2}\b')


def _rel(fp, root_dir):
    try:
        return str(Path(fp).resolve().relative_to(Path(root_dir).resolve()))
    except ValueError:
        return str(fp)


def _docstring_ids(tree):
    """ast node ids of every docstring, so R13b can skip them."""
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            body = getattr(node, 'body', None)
            if body and isinstance(body[0], ast.Expr) and \
               isinstance(body[0].value, ast.Constant) and \
               isinstance(body[0].value.value, str):
                ids.add(id(body[0].value))
    return ids


def check_r13_single_code_path(py_files, root_dir):
    failures = []
    for fp in py_files:
        rel = _rel(fp, root_dir)
        tree = parse_ast(fp)
        if not tree:
            continue

        # R13a - kernel call sites
        if rel not in R13_KERNEL_CALLERS:
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                fn = node.func
                name = fn.id if isinstance(fn, ast.Name) else (
                    fn.attr if isinstance(fn, ast.Attribute) else None)
                if name == R13_KERNEL:
                    failures.append(
                        f"{fp}:{node.lineno} - R13a calls {R13_KERNEL}() outside "
                        f"engine/backtest.py: this produces trades from an undivided "
                        f"series. Call run_backtest(), which returns all three periods.")

        # R13b - date literals
        if rel != R13_DATE_HOME:
            docs = _docstring_ids(tree)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if id(node) in docs:
                        continue
                    found = R13_DATE_RE.findall(node.value)
                    if found:
                        for d in sorted(set(found)):
                            failures.append(
                                f"{fp}:{node.lineno} - R13b date literal {d!r} "
                                f"outside {R13_DATE_HOME}. Import the boundary from "
                                f"periods.py; do not restate it.")
    return failures


# --- R14: ONE writer for the dashboard's artefacts -------------------------
#
# The dashboard is built from results/spec11_grid* -- the parquet, the curves,
# the panels and the hours JSON. Exactly one module may write them.
#
# This rule exists because the repo already drifted this way once: a second
# sweep runner (grid_sweep.py) grew parallelism, a survivorship gate and run
# archiving, while the runner that actually fed the dashboard had none of
# them. Both were correct; they were just different programs doing one job,
# and nothing complained for days. A rule complains immediately.
R14_ARTEFACT_WRITER = os.path.join('rig', 'sweep.py')
R14_ARTEFACT_STEMS = ('spec11_grid', 'curves_dir', '_panels.json',
                      '_curve_times.json', '_hours.json')
# Writing calls. A file that merely READS an artefact is unaffected.
R14_WRITE_CALLS = ('to_parquet', 'save', 'write_text', 'write_bytes')


def check_r14_one_artefact_writer(py_files, root_dir):
    failures = []
    for fp in py_files:
        rel = _rel(fp, root_dir)
        if rel == R14_ARTEFACT_WRITER or _is_test_entry(fp):
            continue
        tree = parse_ast(fp)
        if not tree:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (
                fn.id if isinstance(fn, ast.Name) else '')
            if name not in R14_WRITE_CALLS:
                continue
            # Does any argument mention an artefact path?
            for arg in ast.walk(node):
                if (isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                        and any(stem in arg.value for stem in R14_ARTEFACT_STEMS)):
                    failures.append(
                        f"{fp}:{node.lineno} - R14 writes a dashboard artefact "
                        f"({arg.value!r}) outside {R14_ARTEFACT_WRITER}. One "
                        f"sweep writes the artefacts; a second writer is how "
                        f"two runners silently diverge.")
                    break
    return failures


# --- R15: what ran must be recorded before results are seen ----------------
#
# ORIGINAL FORM: parameters were banned from grid_sweep.py and had to live in a
# prereg/*.md plan file, so that what ran and what was registered were the same
# object. That was the right INTENT with the wrong mechanism: the plan file was
# a second place to edit, and it did not actually prove that the file was
# unchanged when the sweep ran.
#
# CURRENT FORM: parameters live in grid_sweep.py, and grid_sweep.py must be in
# the archive fingerprint. rig/archive.py records a content hash of every
# fingerprinted file plus the git commit and a dirty flag on every run, so the
# archive says exactly what ran -- which is what the original rule was reaching
# for. If grid_sweep.py ever drops out of that list, a sweep could be run with
# different parameters and leave no trace of it, and this rule fails.
R15_PLAN_FILE = 'grid_sweep.py'
R15_FINGERPRINT_HOME = os.path.join('rig', 'archive.py')


def check_r15_plan_is_fingerprinted(py_files, root_dir):
    home = root_dir / R15_FINGERPRINT_HOME
    if not home.exists():
        return [f"{home}:0 - R15 cannot verify: {R15_FINGERPRINT_HOME} is missing"]

    tree = parse_ast(home)
    if not tree:
        return [f"{home}:0 - R15 cannot parse {R15_FINGERPRINT_HOME}"]

    listed = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'FINGERPRINTED'
                        for t in node.targets)):
            for elt in ast.walk(node.value):
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    listed.add(elt.value)

    if R15_PLAN_FILE not in listed:
        return [f"{home}:0 - R15 {R15_PLAN_FILE} is not in FINGERPRINTED. "
                f"It holds the sweep's parameters, so a run could change what "
                f"was tested and leave no record of it. Add it."]
    return []


def run_all(root_dir=None):
    if root_dir is None:
        # guard.py lives in rig/ now, but it audits the WHOLE repo -- root is
        # one level up. Anchored to this file rather than to the cwd so the
        # guard is the same audit however it is invoked.
        root_dir = Path(__file__).resolve().parent.parent
    else:
        root_dir = Path(root_dir)
        
    py_files = get_all_py_files(root_dir)
    if root_dir in py_files:
        py_files.remove(root_dir)
    
    # We want to scan the fixture if it's passed explicitly, so let's allow finding py files in the target root
    if "fixture" in str(root_dir):
        # override get_all_py_files to not exclude fixture if it is the root
        py_files = []
        for root, dirs, files in os.walk(root_dir):
            for file in files:
                if file.endswith('.py'):
                    py_files.append(Path(root) / file)
                    
    checks = {
        "R1a (Filenames)": lambda: check_r1a_filenames(py_files),
        "R1b (Duplicate Classes)": lambda: check_r1b_duplicate_classes(py_files),
        "R1c (Symbology Numerics)": lambda: check_r1c_symbology(py_files),
        "R2 (Dead Code)": lambda: check_r2_dead_code(py_files, root_dir),
        "R3 (Future Data)": lambda: check_r3_future_data(py_files),
        "R7 (Mandatory Costs)": lambda: check_r7_costs(py_files),
        "R9 (Oracle Isolation)": lambda: check_r9_oracle_isolation(py_files, root_dir),
        "R10 (Web Layer Isolation)": lambda: check_r10_web_isolation(py_files, root_dir),
        "R11 (Dashboard Isolation)": lambda: check_r11_dashboard_isolation(py_files, root_dir),
        "R12 (Strategy Purity)": lambda: check_r12_strategy_purity(py_files, root_dir),
        "R13 (Single Code Path)": lambda: check_r13_single_code_path(py_files, root_dir),
        "R14 (One Artefact Writer)": lambda: check_r14_one_artefact_writer(py_files, root_dir),
        "R15 (Plan Is Fingerprinted)": lambda: check_r15_plan_is_fingerprinted(py_files, root_dir),
        "R16 (Validated Is Computed)": lambda: check_r16_validated_is_computed(py_files, root_dir)
    }
    
    failed = False
    for rule, func in checks.items():
        failures = func()
        if failures:
            failed = True
            print(f"[FAIL] {rule}")
            for f in failures:
                print(f"       -> {f}")
        else:
            print(f"[PASS] {rule}")
            
    if failed:
        sys.exit(1)

# --- R16: VALIDATED is computed, never written by hand (A98, design v2 section 4) ----------------------
# The evidence state VALIDATED may only come from rig.global_index.evaluate_experiment, which checks that the
# judged period was never displayed or used for selection before the freeze. A bare 'VALIDATED' constant or a
# call to the private writer anywhere else is a second, unchecked door to the same claim.
R16_HOME = os.path.join('rig', 'global_index.py')


def check_r16_validated_is_computed(py_files, root_dir):
    failures = []
    for fp in py_files:
        rel = _rel(fp, root_dir)
        if rel in (R16_HOME, os.path.join('rig', 'guard.py')) or _is_test_entry(fp):
            continue
        tree = parse_ast(fp)
        if not tree:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value == 'VALIDATED':
                failures.append(f"{fp}:{node.lineno} - R16 'VALIDATED' outside {R16_HOME}: only "
                                f"global_index.evaluate_experiment may set it")
            if isinstance(node, ast.Call):
                fn = node.func
                name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else '')
                if name == '_write_evidence':
                    failures.append(f"{fp}:{node.lineno} - R16 private evidence writer called outside {R16_HOME}")
    return failures


if __name__ == '__main__':
    target = sys.argv[1] if len(sys.argv) > 1 else None
    run_all(target)
