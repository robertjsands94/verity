"""Where things are on disk, in one place.

Deliberately a leaf: it imports nothing but `pathlib`, so every layer -- the
engine, the oracle, the web build, the tests -- can use it without creating an
import cycle and without an isolation rule (R9, R10, R11) being crossed to
reach a filename.

It exists because the Part A move made every `open('symbology.yaml')` wrong at
once. Those call sites were resolving against the CURRENT WORKING DIRECTORY,
which happened to be the repo root; the file is now `rig/symbology.yaml`, and
a second round of cwd-relative guesses would break again the next time
something moves. These constants are anchored to this file's own location, so
they are correct no matter where a script is run from.
"""

from pathlib import Path

RIG = Path(__file__).resolve().parent
ROOT = RIG.parent

SYMBOLOGY = RIG / 'symbology.yaml'

DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
STRATEGIES = ROOT / 'strategies'
PREREG = ROOT / 'prereg'
WEB = RIG / 'web'

# The built dashboard, which lives beside the builder that writes it.
DASHBOARD_HTML = WEB / 'AlphaHunter.html'

# The raw front-month series every run loads (SPEC 11: the full series; the
# window is not a caller's to choose).
NQ_RAW = DATA / 'candle data' / 'NQ_raw.parquet'
