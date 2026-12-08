"""eqhazard.motion: ground-motion transforms, helpers and provenance tags (lazy re-exports).

Governing equations
    None; this module only re-exports names.
Design accuracy
    Not applicable.
AD modes and non-smooth points
    Not applicable.
Invariants
    ``__all__`` equals the keys of ``_EXPORTS``; every exported name is the object of the submodule that
    owns it (``tests/unit/motion/test_imports.py``).
Provenance behaviour
    Not applicable.
Validity range
    Not applicable.
Known limitations
    Re-exports are lazy (module-level ``__getattr__``, contract 2.10 and R21). ``core/interfaces.py`` imports
    ``eqhazard.motion.provenance``, which runs ``eqhazard/motion/__init__.py`` first, so an eager import of a
    submodule that imports ``core.interfaces`` would see a half-initialised module. Submodules load on first
    access of a name; ``from eqhazard.motion import <submodule>`` still works (``AttributeError`` makes the
    import system load the submodule).
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from eqhazard.motion.baseline import (
        PolynomialBaseline as PolynomialBaseline,
    )
    from eqhazard.motion.baseline import (
        polynomial_trend as polynomial_trend,
    )
    from eqhazard.motion.filters import (
        ButterworthIIR as ButterworthIIR,
    )
    from eqhazard.motion.filters import (
        FilterKind as FilterKind,
    )
    from eqhazard.motion.filters import (
        analytic_magnitude as analytic_magnitude,
    )
    from eqhazard.motion.filters import (
        butterworth_poles as butterworth_poles,
    )
    from eqhazard.motion.filters import (
        butterworth_sos as butterworth_sos,
    )
    from eqhazard.motion.filters import (
        section_conditioning as section_conditioning,
    )
    from eqhazard.motion.filters import (
        sos_filter as sos_filter,
    )
    from eqhazard.motion.filters import (
        sos_filtfilt as sos_filtfilt,
    )
    from eqhazard.motion.filters import (
        sos_response as sos_response,
    )
    from eqhazard.motion.motion import (
        batch_motions as batch_motions,
    )
    from eqhazard.motion.motion import (
        check_motion as check_motion,
    )
    from eqhazard.motion.motion import (
        masked_acc as masked_acc,
    )
    from eqhazard.motion.motion import (
        pad_to_capacity as pad_to_capacity,
    )
    from eqhazard.motion.motion import (
        stack_components as stack_components,
    )
    from eqhazard.motion.motion import (
        step_source as step_source,
    )
    from eqhazard.motion.motion import (
        time_axis as time_axis,
    )
    from eqhazard.motion.motion import (
        unbatch as unbatch,
    )
    from eqhazard.motion.provenance import (
        Provenance as Provenance,
    )
    from eqhazard.motion.provenance import (
        after_scaling as after_scaling,
    )
    from eqhazard.motion.provenance import (
        combine as combine,
    )
    from eqhazard.motion.provenance import (
        mix as mix,
    )
    from eqhazard.motion.provenance import (
        rank as rank,
    )
    from eqhazard.motion.resample import (
        SincResample as SincResample,
    )
    from eqhazard.motion.resample import (
        design_bounds as design_bounds,
    )
    from eqhazard.motion.resample import (
        fir_response as fir_response,
    )
    from eqhazard.motion.resample import (
        kaiser_sinc_taps as kaiser_sinc_taps,
    )
    from eqhazard.motion.resample import (
        rational_ratio as rational_ratio,
    )
    from eqhazard.motion.rotate import (
        RotatePair as RotatePair,
    )
    from eqhazard.motion.rotate import (
        rotate_components as rotate_components,
    )
    from eqhazard.motion.window import (
        CosineTaper as CosineTaper,
    )
    from eqhazard.motion.window import (
        TimeWindow as TimeWindow,
    )
    from eqhazard.motion.window import (
        ZeroPad as ZeroPad,
    )
    from eqhazard.motion.window import (
        cosine_taper_weights as cosine_taper_weights,
    )

__all__ = [
    "ButterworthIIR",
    "CosineTaper",
    "FilterKind",
    "PolynomialBaseline",
    "Provenance",
    "RotatePair",
    "SincResample",
    "TimeWindow",
    "ZeroPad",
    "after_scaling",
    "analytic_magnitude",
    "batch_motions",
    "butterworth_poles",
    "butterworth_sos",
    "check_motion",
    "combine",
    "cosine_taper_weights",
    "design_bounds",
    "fir_response",
    "kaiser_sinc_taps",
    "masked_acc",
    "mix",
    "pad_to_capacity",
    "polynomial_trend",
    "rank",
    "rational_ratio",
    "rotate_components",
    "section_conditioning",
    "sos_filter",
    "sos_filtfilt",
    "sos_response",
    "stack_components",
    "step_source",
    "time_axis",
    "unbatch",
]

_EXPORTS: dict[str, str] = {
    "ButterworthIIR": "filters",
    "CosineTaper": "window",
    "FilterKind": "filters",
    "PolynomialBaseline": "baseline",
    "Provenance": "provenance",
    "RotatePair": "rotate",
    "SincResample": "resample",
    "TimeWindow": "window",
    "ZeroPad": "window",
    "after_scaling": "provenance",
    "analytic_magnitude": "filters",
    "batch_motions": "motion",
    "butterworth_poles": "filters",
    "butterworth_sos": "filters",
    "check_motion": "motion",
    "combine": "provenance",
    "cosine_taper_weights": "window",
    "design_bounds": "resample",
    "fir_response": "resample",
    "kaiser_sinc_taps": "resample",
    "masked_acc": "motion",
    "mix": "provenance",
    "pad_to_capacity": "motion",
    "polynomial_trend": "baseline",
    "rank": "provenance",
    "rational_ratio": "resample",
    "rotate_components": "rotate",
    "section_conditioning": "filters",
    "sos_filter": "filters",
    "sos_filtfilt": "filters",
    "sos_response": "filters",
    "stack_components": "motion",
    "step_source": "motion",
    "time_axis": "motion",
    "unbatch": "motion",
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
