"""Explicit, immutable tuple of registered models.

Each phase appends its ``ModelEntry`` rows here as one splat line per family; there are no import-time
decorator side effects. Phase 0 registers nothing; ``eqhazard.registry.select`` turns an empty selection into
an error so that generated tests cannot pass vacuously.

Phase 01 pre-allocates one import slot and one tuple slot per motion-transform module (alphabetical, one comment
line each, separated by unchanged separator lines so parallel branches merge without conflicts). The worker that
adds a module replaces its two slot lines, in the same commit that adds the classes:
``# slot-import: <module>`` becomes ``from eqhazard.motion.<module> import ENTRIES as <MODULE>_ENTRIES`` and
``# slot-all: <module>`` becomes ``*<MODULE>_ENTRIES,``. The separator lines are never edited.

Phase 02 does the same for the intensity-measure modules (``# slot-import-im: <module>`` becomes
``from eqhazard.im.<module> import ENTRIES as <MODULE>_ENTRIES``; ``# slot-all-im: <module>`` becomes
``*<MODULE>_ENTRIES,``), placed before the motion slots because ``eqhazard.im`` sorts first.
"""

from eqhazard.core.interfaces import ModelEntry

# ----------------------------------------------------------------------------
# slot-import-im: duration (W5)
# ----------------------------------------------------------------------------
from eqhazard.im.fourier import ENTRIES as FOURIER_ENTRIES

# ----------------------------------------------------------------------------
# slot-import-im: response_spectrum (W3)
# ----------------------------------------------------------------------------
# slot-import-im: rotd (W4)
# ----------------------------------------------------------------------------
# slot-import-im: sa_avg (W5)
# ----------------------------------------------------------------------------
# slot-import-im: scalar (W5)
# ----------------------------------------------------------------------------
from eqhazard.motion.baseline import ENTRIES as BASELINE_ENTRIES

# ----------------------------------------------------------------------------
from eqhazard.motion.filters import ENTRIES as FILTERS_ENTRIES

# ----------------------------------------------------------------------------
from eqhazard.motion.resample import ENTRIES as RESAMPLE_ENTRIES

# ----------------------------------------------------------------------------
from eqhazard.motion.rotate import ENTRIES as ROTATE_ENTRIES

# ----------------------------------------------------------------------------
from eqhazard.motion.window import ENTRIES as WINDOW_ENTRIES

# ----------------------------------------------------------------------------
# phase 04 slots (one comment line per module; the worker that adds a module replaces its two slot lines)
# slot-import: source.area
# slot-import: source.fault
# slot-import: source.mfd
from eqhazard.source.msr import ENTRIES as MSR_ENTRIES

# slot-import: source.point
# ----------------------------------------------------------------------------

__all__ = ["ALL"]

ALL: tuple[ModelEntry, ...] = (
    # ------------------------------------------------------------------------
    # slot-all-im: duration (W5)
    # ------------------------------------------------------------------------
    *FOURIER_ENTRIES,
    # ------------------------------------------------------------------------
    # slot-all-im: response_spectrum (W3)
    # ------------------------------------------------------------------------
    # slot-all-im: rotd (W4)
    # ------------------------------------------------------------------------
    # slot-all-im: sa_avg (W5)
    # ------------------------------------------------------------------------
    # slot-all-im: scalar (W5)
    # ------------------------------------------------------------------------
    *BASELINE_ENTRIES,
    # ------------------------------------------------------------------------
    *FILTERS_ENTRIES,
    # ------------------------------------------------------------------------
    *RESAMPLE_ENTRIES,
    # ------------------------------------------------------------------------
    *ROTATE_ENTRIES,
    # ------------------------------------------------------------------------
    *WINDOW_ENTRIES,
    # ------------------------------------------------------------------------
    # phase 04 slots
    # slot-all: source.area
    # slot-all: source.fault
    # slot-all: source.mfd
    *MSR_ENTRIES,
    # slot-all: source.point
    # ------------------------------------------------------------------------
)
