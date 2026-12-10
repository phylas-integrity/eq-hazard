"""eqhazard.source: seismic sources, rupture sets and rupture geometry (lazy re-exports).

Governing equations
    None; this module only re-exports names.
Design accuracy
    Not applicable.
AD modes and non-smooth points
    Not applicable.
Invariants
    ``__all__`` equals the keys of ``_EXPORTS``; every exported name is the object of the submodule that owns it
    (``tests/unit/source/test_geometry.py``).
Provenance behaviour
    Not applicable.
Validity range
    Not applicable.
Known limitations
    Re-exports are lazy (module-level ``__getattr__``): nothing is imported eagerly, so importing this package
    never imports ``core.interfaces`` (lesson 4). ``ENTRIES`` and ``REFERENCE_KEYS`` of the model modules are not
    re-exported (the names collide); read them from the submodule.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from eqhazard.source.area import AreaSource as AreaSource
    from eqhazard.source.distances import AD_MODES as AD_MODES
    from eqhazard.source.distances import NON_SMOOTH as NON_SMOOTH
    from eqhazard.source.distances import Distances as Distances
    from eqhazard.source.distances import plane_distances as plane_distances
    from eqhazard.source.distances import rupture_context as rupture_context
    from eqhazard.source.distances import rupture_distances as rupture_distances
    from eqhazard.source.distances import sqrt_safe as sqrt_safe
    from eqhazard.source.fault import FloatingLayout as FloatingLayout
    from eqhazard.source.fault import PlanarFaultSource as PlanarFaultSource
    from eqhazard.source.geometry import check_convex_ccw as check_convex_ccw
    from eqhazard.source.geometry import clip_cells_to_polygon as clip_cells_to_polygon
    from eqhazard.source.geometry import plane_frame as plane_frame
    from eqhazard.source.geometry import polygon_area_centroid as polygon_area_centroid
    from eqhazard.source.geometry import rupture_corners as rupture_corners
    from eqhazard.source.geometry import site_coordinates as site_coordinates
    from eqhazard.source.mfd import TruncatedGR as TruncatedGR
    from eqhazard.source.mfd import YoungsCoppersmith1985 as YoungsCoppersmith1985
    from eqhazard.source.mfd import binned_moment_rate as binned_moment_rate
    from eqhazard.source.mfd import exprel as exprel
    from eqhazard.source.mfd import fault_moment_rate as fault_moment_rate
    from eqhazard.source.mfd import moment_per_event as moment_per_event
    from eqhazard.source.msr import Leonard2010 as Leonard2010
    from eqhazard.source.msr import LogLinearScaling as LogLinearScaling
    from eqhazard.source.msr import RakeClass as RakeClass
    from eqhazard.source.msr import WellsCoppersmith1994 as WellsCoppersmith1994
    from eqhazard.source.msr import classify_rake as classify_rake
    from eqhazard.source.msr import evaluate_rows as evaluate_rows
    from eqhazard.source.msr import magnitude_in_validity as magnitude_in_validity
    from eqhazard.source.msr import power_law_segments as power_law_segments
    from eqhazard.source.point import PointSource as PointSource
    from eqhazard.source.point import check_depth_weights as check_depth_weights
    from eqhazard.source.point import point_rupture_fields as point_rupture_fields
    from eqhazard.source.rupture import concat_rupture_sets as concat_rupture_sets
    from eqhazard.source.rupture import make_rupture_set as make_rupture_set
    from eqhazard.source.rupture import n_ruptures as n_ruptures
    from eqhazard.source.rupture import reverse_strike as reverse_strike

__all__ = [
    "AD_MODES",
    "NON_SMOOTH",
    "AreaSource",
    "Distances",
    "FloatingLayout",
    "Leonard2010",
    "LogLinearScaling",
    "PlanarFaultSource",
    "PointSource",
    "RakeClass",
    "TruncatedGR",
    "WellsCoppersmith1994",
    "YoungsCoppersmith1985",
    "binned_moment_rate",
    "check_convex_ccw",
    "check_depth_weights",
    "classify_rake",
    "clip_cells_to_polygon",
    "concat_rupture_sets",
    "evaluate_rows",
    "exprel",
    "fault_moment_rate",
    "magnitude_in_validity",
    "make_rupture_set",
    "moment_per_event",
    "n_ruptures",
    "plane_distances",
    "plane_frame",
    "point_rupture_fields",
    "polygon_area_centroid",
    "power_law_segments",
    "reverse_strike",
    "rupture_context",
    "rupture_corners",
    "rupture_distances",
    "site_coordinates",
    "sqrt_safe",
]

_EXPORTS: dict[str, str] = {
    "AD_MODES": "distances",
    "AreaSource": "area",
    "Distances": "distances",
    "FloatingLayout": "fault",
    "Leonard2010": "msr",
    "LogLinearScaling": "msr",
    "NON_SMOOTH": "distances",
    "PlanarFaultSource": "fault",
    "PointSource": "point",
    "RakeClass": "msr",
    "TruncatedGR": "mfd",
    "WellsCoppersmith1994": "msr",
    "YoungsCoppersmith1985": "mfd",
    "binned_moment_rate": "mfd",
    "check_convex_ccw": "geometry",
    "check_depth_weights": "point",
    "classify_rake": "msr",
    "clip_cells_to_polygon": "geometry",
    "concat_rupture_sets": "rupture",
    "evaluate_rows": "msr",
    "exprel": "mfd",
    "fault_moment_rate": "mfd",
    "magnitude_in_validity": "msr",
    "make_rupture_set": "rupture",
    "moment_per_event": "mfd",
    "n_ruptures": "rupture",
    "plane_distances": "distances",
    "plane_frame": "geometry",
    "point_rupture_fields": "point",
    "polygon_area_centroid": "geometry",
    "power_law_segments": "msr",
    "reverse_strike": "rupture",
    "rupture_context": "distances",
    "rupture_corners": "geometry",
    "rupture_distances": "distances",
    "site_coordinates": "geometry",
    "sqrt_safe": "distances",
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
