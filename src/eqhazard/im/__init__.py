# why: modules owned by later Phase 02 waves are unresolved until merged; both rules relax for this re-export file
# pyright: reportMissingImports=false, reportUnknownVariableType=false
"""eqhazard.im: intensity measures (lazy re-exports).

Governing equations
    None; this module only re-exports names (equations E1 to E19 live in the owning modules, contract phase-02).
Design accuracy
    Not applicable.
AD modes and non-smooth points
    Not applicable.
Invariants
    ``__all__`` equals the keys of ``_EXPORTS``; every exported name is the object of the submodule that owns it
    (``tests/unit/im/test_imports.py``).
Provenance behaviour
    Not applicable.
Validity range
    Not applicable.
Known limitations
    Re-exports are lazy (module-level ``__getattr__``). ``core/interfaces.py`` imports ``eqhazard.motion.provenance``;
    an eager import of a submodule that imports ``core.interfaces`` would see a half-initialised module. All names
    are declared up front; a name whose owning module is not yet merged raises ``ModuleNotFoundError`` on access.
    ``response_spectrum`` names both the function and its module. Once the submodule is imported before the package
    attribute is first read, ``eqhazard.im.response_spectrum`` is the module (the import system binds it); if the
    attribute is read first it is the function. Use ``from eqhazard.im.response_spectrum import response_spectrum``
    for the function; ``tests/unit/im/test_imports.py`` pins both orders.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from eqhazard.im.duration import (
        SignificantDuration as SignificantDuration,
    )
    from eqhazard.im.duration import (
        crossing_time as crossing_time,
    )
    from eqhazard.im.duration import (
        husid as husid,
    )
    from eqhazard.im.fourier import (
        SmoothedFAS as SmoothedFAS,
    )
    from eqhazard.im.fourier import (
        fourier_amplitude as fourier_amplitude,
    )
    from eqhazard.im.fourier import (
        fourier_transform as fourier_transform,
    )
    from eqhazard.im.fourier import (
        konno_ohmachi_smooth as konno_ohmachi_smooth,
    )
    from eqhazard.im.fourier import (
        konno_ohmachi_weights as konno_ohmachi_weights,
    )
    from eqhazard.im.response_spectrum import (
        ResponseSpectrum as ResponseSpectrum,
    )
    from eqhazard.im.response_spectrum import (
        SpectrumKind as SpectrumKind,
    )
    from eqhazard.im.response_spectrum import (
        response_spectrum as response_spectrum,
    )
    from eqhazard.im.rotd import RotD as RotD
    from eqhazard.im.rotd import rotd_peaks as rotd_peaks
    from eqhazard.im.sa_avg import SaAvg as SaAvg
    from eqhazard.im.scalar import (
        CAV as CAV,
    )
    from eqhazard.im.scalar import (
        AriasIntensity as AriasIntensity,
    )
    from eqhazard.im.scalar import (
        PeakMotion as PeakMotion,
    )
    from eqhazard.im.scalar import (
        pl_abs_integral as pl_abs_integral,
    )
    from eqhazard.im.scalar import (
        pl_energy as pl_energy,
    )
    from eqhazard.im.scalar import (
        pl_velocity_displacement as pl_velocity_displacement,
    )
    from eqhazard.im.sdof import (
        SDOFCoefficients as SDOFCoefficients,
    )
    from eqhazard.im.sdof import (
        newmark_history as newmark_history,
    )
    from eqhazard.im.sdof import (
        newmark_history_np as newmark_history_np,
    )
    from eqhazard.im.sdof import (
        sdof_coefficients as sdof_coefficients,
    )
    from eqhazard.im.sdof import (
        sdof_coefficients_np as sdof_coefficients_np,
    )
    from eqhazard.im.sdof import (
        sdof_history as sdof_history,
    )
    from eqhazard.im.sdof import (
        sdof_history_np as sdof_history_np,
    )
    from eqhazard.im.sdof import (
        sdof_peaks as sdof_peaks,
    )
    from eqhazard.im.sdof import (
        sdof_peaks_np as sdof_peaks_np,
    )
    from eqhazard.im.sdof import (
        sdof_scan as sdof_scan,
    )

__all__ = [
    "CAV",
    "AriasIntensity",
    "PeakMotion",
    "ResponseSpectrum",
    "RotD",
    "SDOFCoefficients",
    "SaAvg",
    "SignificantDuration",
    "SmoothedFAS",
    "SpectrumKind",
    "crossing_time",
    "fourier_amplitude",
    "fourier_transform",
    "husid",
    "konno_ohmachi_smooth",
    "konno_ohmachi_weights",
    "newmark_history",
    "newmark_history_np",
    "pl_abs_integral",
    "pl_energy",
    "pl_velocity_displacement",
    "response_spectrum",
    "rotd_peaks",
    "sdof_coefficients",
    "sdof_coefficients_np",
    "sdof_history",
    "sdof_history_np",
    "sdof_peaks",
    "sdof_peaks_np",
    "sdof_scan",
]

_EXPORTS: dict[str, str] = {
    "AriasIntensity": "scalar",
    "CAV": "scalar",
    "PeakMotion": "scalar",
    "ResponseSpectrum": "response_spectrum",
    "RotD": "rotd",
    "SDOFCoefficients": "sdof",
    "SaAvg": "sa_avg",
    "SignificantDuration": "duration",
    "SmoothedFAS": "fourier",
    "SpectrumKind": "response_spectrum",
    "crossing_time": "duration",
    "fourier_amplitude": "fourier",
    "fourier_transform": "fourier",
    "husid": "duration",
    "konno_ohmachi_smooth": "fourier",
    "konno_ohmachi_weights": "fourier",
    "newmark_history": "sdof",
    "newmark_history_np": "sdof",
    "pl_abs_integral": "scalar",
    "pl_energy": "scalar",
    "pl_velocity_displacement": "scalar",
    "response_spectrum": "response_spectrum",
    "rotd_peaks": "rotd",
    "sdof_coefficients": "sdof",
    "sdof_coefficients_np": "sdof",
    "sdof_history": "sdof",
    "sdof_history_np": "sdof",
    "sdof_peaks": "sdof",
    "sdof_peaks_np": "sdof",
    "sdof_scan": "sdof",
}


def __getattr__(name: str) -> Any:
    """Import the owning submodule on first access of an exported name.

    Parameters
    ----------
    name : str
        Attribute requested from the package.

    Returns
    -------
    object
        The exported object (also cached in the package namespace).

    Raises
    ------
    AttributeError
        If ``name`` is not exported.
    """
    owner = _EXPORTS.get(name)
    if owner is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{owner}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return the module namespace plus every exported name."""
    return sorted({*globals(), *_EXPORTS})
