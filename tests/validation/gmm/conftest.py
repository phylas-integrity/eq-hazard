"""Make the helper modules next to the tests importable (``--import-mode=importlib`` does not add the folder).

Also import pygmm once here, with warnings off and a forced collection: pygmm 0.9.1 opens its JSON data files at
import without closing them, and under ``filterwarnings = error`` the resulting ResourceWarning would be raised in
whichever test happens to trigger the garbage collection. An import failure is left to the version test, which fails.
"""

import contextlib
import gc
import pathlib
import sys
import warnings

_HERE = str(pathlib.Path(__file__).parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    with contextlib.suppress(ImportError):
        import pygmm  # noqa: F401
    gc.collect()
    gc.collect()
