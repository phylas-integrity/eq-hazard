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

Phase 03 pre-allocates one import slot and one tuple slot per ground-motion module (ask14, bssa14, cb14, the
correlation model bj08, cy14, i14), placed before the intensity-measure slots because ``eqhazard.gmm`` sorts first.
The worker keeps the slot comment (``# slot-import-gmm: <module> (Wn)`` and ``# slot-all-gmm: <module> (Wn)``) and
adds its import line (``from eqhazard.gmm.<module> import ENTRIES as <MODULE>_ENTRIES``; for bj08 the module is
``eqhazard.gmm.correlation.bj08``) or its splat line (``*<MODULE>_ENTRIES,``) directly after it. Separators are
never edited. ``GMMLogicTree`` is a combinator and is not registered (R7).
"""

from eqhazard.core.interfaces import ModelEntry

# ----------------------------------------------------------------------------
# slot-import-gmm: ask14 (W1)
from eqhazard.gmm.ask14 import ENTRIES as ASK14_ENTRIES

# ----------------------------------------------------------------------------
# slot-import-gmm: bssa14 (W2)
from eqhazard.gmm.bssa14 import ENTRIES as BSSA14_ENTRIES

# ----------------------------------------------------------------------------
# slot-import-gmm: cb14 (W3)
from eqhazard.gmm.cb14 import ENTRIES as CB14_ENTRIES

# ----------------------------------------------------------------------------
# slot-import-gmm: bj08 (W7)
from eqhazard.gmm.correlation.bj08 import ENTRIES as BJ08_ENTRIES

# ----------------------------------------------------------------------------
# slot-import-gmm: cy14 (W4)
from eqhazard.gmm.cy14 import ENTRIES as CY14_ENTRIES

# ----------------------------------------------------------------------------
# slot-import-gmm: i14 (W5)
from eqhazard.gmm.i14 import ENTRIES as I14_ENTRIES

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
# phase 08 slots (the worker that adds a stochastic model replaces its two slot lines in the commit that adds the class)
# ----------------------------------------------------------------------------
from eqhazard.stochastic.boore_point import ENTRIES as BOORE_POINT_ENTRIES

# ----------------------------------------------------------------------------
from eqhazard.stochastic.rdk.model import ENTRIES as RDK_ENTRIES
# ----------------------------------------------------------------------------

__all__ = ["ALL"]

ALL: tuple[ModelEntry, ...] = (
    # ----------------------------------------------------------------------------
    # slot-all-gmm: ask14 (W1)
    *ASK14_ENTRIES,
    # ----------------------------------------------------------------------------
    # slot-all-gmm: bssa14 (W2)
    *BSSA14_ENTRIES,
    # ----------------------------------------------------------------------------
    # slot-all-gmm: cb14 (W3)
    *CB14_ENTRIES,
    # ----------------------------------------------------------------------------
    # slot-all-gmm: bj08 (W7)
    *BJ08_ENTRIES,
    # ----------------------------------------------------------------------------
    # slot-all-gmm: cy14 (W4)
    *CY14_ENTRIES,
    # ----------------------------------------------------------------------------
    # slot-all-gmm: i14 (W5)
    *I14_ENTRIES,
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
    # phase 08 slots
    # ------------------------------------------------------------------------
    *BOORE_POINT_ENTRIES,
    # ------------------------------------------------------------------------
    *RDK_ENTRIES,
    # ------------------------------------------------------------------------
)
