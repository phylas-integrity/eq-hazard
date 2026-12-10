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
from eqhazard.im.duration import ENTRIES as DURATION_ENTRIES

# ----------------------------------------------------------------------------
from eqhazard.im.fourier import ENTRIES as FOURIER_ENTRIES

# ----------------------------------------------------------------------------
from eqhazard.im.response_spectrum import ENTRIES as RESPONSE_SPECTRUM_ENTRIES

# ----------------------------------------------------------------------------
# slot-import-im: rotd (W4)
from eqhazard.im.rotd import ENTRIES as ROTD_ENTRIES

# ----------------------------------------------------------------------------
# slot-import-im: sa_avg (W5)
from eqhazard.im.sa_avg import ENTRIES as SA_AVG_ENTRIES

# ----------------------------------------------------------------------------
from eqhazard.im.scalar import ENTRIES as SCALAR_ENTRIES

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
from eqhazard.source.area import ENTRIES as AREA_ENTRIES
from eqhazard.source.fault import ENTRIES as FAULT_ENTRIES
from eqhazard.source.mfd import ENTRIES as MFD_ENTRIES
from eqhazard.source.msr import ENTRIES as MSR_ENTRIES
from eqhazard.source.point import ENTRIES as POINT_ENTRIES

# ----------------------------------------------------------------------------

__all__ = ["ALL"]

ALL: tuple[ModelEntry, ...] = (
    # ------------------------------------------------------------------------
    *DURATION_ENTRIES,
    # ------------------------------------------------------------------------
    *FOURIER_ENTRIES,
    # ------------------------------------------------------------------------
    *RESPONSE_SPECTRUM_ENTRIES,
    # ------------------------------------------------------------------------
    # slot-all-im: rotd (W4)
    *ROTD_ENTRIES,
    # ------------------------------------------------------------------------
    # slot-all-im: sa_avg (W5)
    *SA_AVG_ENTRIES,
    # ------------------------------------------------------------------------
    *SCALAR_ENTRIES,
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
    *AREA_ENTRIES,
    *FAULT_ENTRIES,
    *MFD_ENTRIES,
    *MSR_ENTRIES,
    *POINT_ENTRIES,
    # ------------------------------------------------------------------------
)
